"""Prepare frozen evidence packets; never generate scientific adjudications.

Run with explicitly configured frozen inputs. No API or literature retrieval occurs.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RELEASE = Path(os.environ.get('AIPROBLEM_INTEGRATION_BASE', 'data/final/releases/navigator-source-library-v1'))
OUT = Path(os.environ.get('AIPROBLEM_INTEGRATION_WORK', str(Path(__file__).resolve().parent)))
BATCH_SIZE = 8


def indexed(path):
    result = {}
    with path.open() as stream:
        for number, text in enumerate(stream, 1):
            if not text.strip():
                continue
            row = json.loads(text)
            if row['item_id'] in result:
                raise ValueError(f'duplicate ID in {path}: {row["item_id"]}')
            result[row['item_id']] = (number, row)
    return result


def write_jsonl(path, records):
    with path.open('x') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')


def review_projection(packet):
    """Lossless reasoning/claims plus available text on retained solution papers.

    Off-topic General candidates remain in the full packet; the compact view
    includes their recorded summaries and citations. On-topic candidate texts
    and all AI hit texts are retained without truncation.
    """
    ai, general = packet['ai'], packet['general']
    candidates = []
    if packet['general_trace']:
        candidates = packet['general_trace'][-1]['event'].get('candidates', [])
    view = {
        'integration_index': packet['integration_index'],
        'item_id': packet['item_id'],
        'canonical_problem': ai['canonical_problem'],
        'domain': ai['domain'],
        'original_general_level': general['general_solution_level'],
        'ai_level': ai['solved_level'],
        'ai_reasoning': ai['reasoning'],
        'ai_adjudication': ai.get('adjudication'),
        'ai_missing_evidence': ai.get('missing_evidence'),
        'ai_key_paper_url': ai.get('key_paper_url'),
        'ai_papers': ai.get('tier1_hits', []) + ai.get('tier2_hits', []) + ai.get('other_hits', []),
        'general': general,
        'general_candidates': [],
        'source_locations': packet['source_locations'],
    }
    for candidate in candidates:
        if candidate.get('relevance') in ('exact', 'core_subproblem'):
            view['general_candidates'].append(candidate)
        else:
            fields = ('title', 'doi', 'url', 'year', 'evidence_status', 'evidence_type',
                      'relevance', 'scope_coverage', 'evidence_summary', 'produced_solution_result')
            view['general_candidates'].append({k: candidate[k] for k in fields if k in candidate})
    return view


def main():
    inputs = OUT / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    if list(inputs.iterdir()):
        raise RuntimeError('Inputs already exist; frozen packets will not be overwritten')
    ai_path = RELEASE / 'merged/solved/solved_assessments.jsonl'
    general_path = RELEASE / 'merged/general_solution/general_solution_assessments.jsonl'
    ai, general = indexed(ai_path), indexed(general_path)
    ready = indexed(RELEASE / 'merged/agent3/ranked.jsonl')
    sources = indexed(RELEASE / 'general_solution/source_index.jsonl')
    decisions = indexed(RELEASE / 'source_decisions.jsonl')
    assert len(ai) == len(general) == len(ready) == 24349
    assert set(ai) == set(general) == set(ready)
    chosen = [i for i in ai if ai[i][1]['solved_level'] > general[i][1]['general_solution_level']]
    chosen.sort(key=lambda i: (-ai[i][1]['solved_level'], general[i][1]['general_solution_level'], i))
    assert len(chosen) == 1077
    packets, schedules = [], defaultdict(dict)
    for index, item_id in enumerate(chosen, 1):
        an, a = ai[item_id]
        gn, g = general[item_id]
        assert a['canonical_problem'] == g['canonical_problem'] == ready[item_id][1]['problem_name']
        sn, source = sources[item_id]
        dn, decision = decisions[item_id]
        packet = {
            'integration_index': index, 'item_id': item_id,
            'identity': {k: a.get(k) for k in ('item_id', 'canonical_problem', 'domain', 'topic_id')},
            'ai': a, 'general': g, 'general_source_index': source,
            'whole_chain_source': decision, 'general_trace': [],
            'source_locations': {
                'release': str(RELEASE),
                'ai': {'path': str(ai_path), 'line': an},
                'general': {'path': str(general_path), 'line': gn},
                'general_source_index': {'path': str(RELEASE / 'general_solution/source_index.jsonl'), 'line': sn},
                'whole_chain_source': {'path': str(RELEASE / 'source_decisions.jsonl'), 'line': dn},
            },
            'evidence_boundary': 'Frozen existing records only; no new retrieval; AI hit text fields are preserved as available, and absent fulltext is not reconstructed.',
        }
        packets.append(packet)
        for line in source['retrieved_line_numbers'] + source['screened_line_numbers']:
            if line in schedules[source['raw_trace_path']]:
                raise ValueError('Trace line assigned to multiple items')
            schedules[source['raw_trace_path']][line] = packet
    for relative_path, wanted in schedules.items():
        with (RELEASE / relative_path).open() as stream:
            for number, text in enumerate(stream, 1):
                if number in wanted:
                    event = json.loads(text)
                    packet = wanted[number]
                    assert event['item_id'] == packet['item_id']
                    packet['general_trace'].append({'path': str(RELEASE / relative_path), 'line': number, 'event': event})
                if number >= max(wanted):
                    break
    for packet in packets:
        expected = packet['general_source_index']
        assert len(packet['general_trace']) == len(expected['retrieved_line_numbers']) + len(expected['screened_line_numbers'])
    for start in range(0, len(packets), BATCH_SIZE):
        batch = packets[start:start + BATCH_SIZE]
        suffix = f'{start + 1:04d}_{start + len(batch):04d}.jsonl'
        write_jsonl(inputs / ('batch_' + suffix), batch)
        write_jsonl(inputs / ('review_' + suffix), [review_projection(p) for p in batch])
    manifest = {
        'release': str(RELEASE), 'input_count': len(packets), 'batch_size': BATCH_SIZE,
        'batch_count': (len(packets) + BATCH_SIZE - 1) // BATCH_SIZE,
        'cells': dict(Counter(f'G{p["general"]["general_solution_level"]}AI{p["ai"]["solved_level"]}' for p in packets)),
        'native_model': 'R03', 'reasoning_effort': 'medium',
        'execution_source': 'independent record review', 'token_usage': None,
        'no_new_retrieval': True, 'original_assessments_modified': False,
        'output_status': 'input_prepared_native_integration_pending',
        'user_rule': 'Existing credible AI progress counts toward the same scientific question; retained AI level is the integrated General floor. Clear evidence contradictions are quarantined for review.',
    }
    with (inputs / 'manifest.json').open('x') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
