"""Export the completed permitted scope without claiming population completion.

Run on Linux with Python 3.10 after every allowed record is annotated or deferred.
This only packages existing annotations; it never creates scientific judgments.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

from prepare_validate import OUT, RELEASE, dump, jsonl, read_rows, validate


def main():
    output_dir = OUT / 'available_results_20261009'
    assert not output_dir.exists(), 'Preserve the existing export; do not overwrite it'
    outputs, packets, book = validate('validate')
    report = json.loads((OUT / 'validation.json').read_text())
    assert report['pending_n'] == 0, 'Permitted records still pending; no export written'
    outputs.sort(key=lambda row: row['index'])
    done = {row['item_id'] for row in outputs}
    deferred = [row for path in sorted(OUT.glob('deferred_records*.jsonl'))
                for row in read_rows(path)]
    deferred.sort(key=lambda row: row['index'])
    held = {row['item_id']: row for row in deferred}
    assert len(held) == len(deferred) and not (done & set(held))
    assert done | set(held) == set(packets)
    assert len(outputs) + len(deferred) == 3031
    plans = [json.loads((OUT / f'resume_allowed_{suffix}.json').read_text())
             for suffix in ['0481_1330', '1331_2180', '2181_3031']]
    for plan in plans:
        allowed = {row['item_id'] for row in plan['allowed_records']}
        assert len(allowed) == plan['allowed_pending_n']
        assert allowed <= done | set(held)

    flat, coverage = [], []
    for row in outputs:
        packet = packets[row['item_id']]
        flat.append({**{key: value for key, value in row.items() if key not in ['anchors', 'flags']},
                     'field': packet['field'], 'source_cohort': packet['source_cohort'],
                     'readiness_class': packet['readiness_class'],
                     'ai_level': packet['ai']['solved_level'],
                     'general_level': packet['general']['general_solution_level'],
                     'flags': '; '.join(row['flags']), 'release_id': RELEASE,
                     'model': 'R03', 'reasoning_effort': 'medium'})
    for packet in sorted(packets.values(), key=lambda row: row['index']):
        key = packet['item_id']
        coverage.append({'index': packet['index'], 'item_id': key,
                         'field': packet['field'], 'source_cohort': packet['source_cohort'],
                         'status': 'annotated' if key in done else held[key]['status'],
                         'reason': '' if key in done else held[key]['reason']})
    table = pd.DataFrame(flat)
    counts = table.assign(category=table.primary_category.fillna('unsupported')).groupby(
        ['field', 'source_cohort', 'target_basis', 'ai_alignment', 'category'],
        dropna=False).size().rename('n').reset_index()
    assert table.item_id.nunique() == len(outputs) and int(counts.n.sum()) == len(outputs)
    summary = {'status': 'restricted_scope_complete_with_deferrals',
               'exported_at': datetime.now(timezone.utc).isoformat(), 'release_id': RELEASE,
               'codebook_version': book['version'], 'input_retrieval_cutoff': '2026-09-04',
               'population_n': 3031, 'annotated_n': len(outputs), 'deferred_n': len(deferred),
               'pending_n': 0, 'population_complete': not deferred,
               'model_config': {'model': 'R03', 'reasoning_effort': 'medium',
                                'source': 'independent record review', 'token_usage': None},
               'alignment_counts': dict(Counter(row['ai_alignment'] for row in outputs)),
               'target_basis_counts': dict(Counter(row['target_basis'] for row in outputs)),
               'deferral_status_counts': dict(Counter(row['status'] for row in deferred)),
               'validation': {'status': report['status'], 'error_n': report['error_n'],
                              'exact_anchor_n': report['exact_anchor_n']},
               'scope_note': 'Original completed records plus user-approved non-biomedical continuation. '
                             'Category counts describe annotated records only, not all 3031 candidates. '
                             'Deferrals are not scientific unsupported judgments.',
               'validation_meaning': report['meaning'], 'formal_release_modified': False}
    output_dir.mkdir()
    jsonl(output_dir / 'annotations.jsonl', outputs)
    table.to_csv(output_dir / 'annotations.csv', index=False)
    jsonl(output_dir / 'deferred_records.jsonl', deferred)
    pd.DataFrame(coverage).to_csv(output_dir / 'coverage.csv', index=False)
    counts.to_csv(output_dir / 'source_data.csv', index=False)
    dump(output_dir / 'summary.json', summary)
    assert len(read_rows(output_dir / 'annotations.jsonl')) == len(outputs)
    assert len(read_rows(output_dir / 'deferred_records.jsonl')) == len(deferred)
    assert len(pd.read_csv(output_dir / 'coverage.csv')) == 3031
    manifest = json.loads((OUT / 'run_manifest.json').read_text())
    manifest['status'] = summary['status']
    manifest['population_complete'] = summary['population_complete']
    manifest['available_results'] = {'path': output_dir.name, 'annotated_n': len(outputs),
                                     'deferred_n': len(deferred), 'pending_n': 0}
    manifest['parallel_execution']['active_annotation_workers'] = 0
    manifest['restricted_scope_completed_at'] = summary['exported_at']
    dump(OUT / 'run_manifest.json', manifest)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
