"""Compute real-data examples. These reduced runs do not reproduce paper estimates."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from release_common import ROOT, safe_main


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def micropile(out):
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(ROOT / 'experiments/micropiled_raft_ai/src'))
    from micropiled_raft_ai.candidate import fit_predict_candidate, project_nonnegative_monotone
    from micropiled_raft_ai.local_trust_runner import _training_oof_benefits, _route_curves, RESIDUAL_NAME
    from micropiled_raft_ai.models import epr_moga_predict
    from micropiled_raft_ai.protocol import curve_metrics
    data = pd.read_csv(ROOT / 'examples/micropiled_curves.csv')
    groups = sorted(data.curve_id.unique())
    train = data[data.curve_id.isin(groups[:4])].copy()
    test = data[data.curve_id.isin(groups[4:])].copy()
    parameters = {'depth': 3, 'l2_leaf_reg': 1.0}
    benefits = _training_oof_benefits(train, parameters, seed=20260716, thread_count=1)
    routes, audit = _route_curves(train, test, benefits)
    residual = fit_predict_candidate('epr_residual_catboost', parameters, train, test, seed=20260716, thread_count=1)
    residual = project_nonnegative_monotone(test, residual)
    epr = project_nonnegative_monotone(test, epr_moga_predict(test))
    route = test.curve_id.map(routes.set_index('curve_id').selected_expert).to_numpy()
    prediction = np.where(route == RESIDUAL_NAME, residual, epr)
    curves, metrics = curve_metrics(test, prediction)
    test.assign(prediction=prediction).to_csv(out / 'micropile_predictions.csv', index=False)
    curves.to_csv(out / 'micropile_curve_metrics.csv', index=False)
    routes.to_csv(out / 'micropile_routes.csv', index=False)
    benefits.to_csv(out / 'micropile_training_oof.csv', index=False)
    return {'train_curves': groups[:4], 'test_curves': groups[4:], 'metrics': metrics,
            'gate': audit, 'scope': 'Six complete curves; four-fold training OOF; held-out curves never fit the gate.'}


def acoustic(out):
    import numpy as np
    import pandas as pd
    evaluator = module('acoustic_evaluation', ROOT / 'experiments/acoustic_emission/evaluate.py')
    data = pd.read_csv(ROOT / 'examples/acoustic_emission.csv')
    t = data[[f'centered_{j}_seconds' for j in range(4)]].to_numpy()
    norm = np.linalg.norm(t, axis=1, keepdims=True)
    if (norm <= 0).any():
        raise ValueError('Zero acoustic vector')
    labels = data.region.to_numpy()
    groups = sorted(set(labels))
    reference = data.role.to_numpy() == 'reference'
    query = data.role.to_numpy() == 'query'
    result = {}
    rows = []
    for name, x in [('raw', t), ('unit', t / norm)]:
        stats, scores, auc, _ = evaluator.score_distances(
            evaluator.distance(x[query], x[reference]), labels[query], labels[reference], groups)
        result[name] = stats
        for (_, row), score, area in zip(data[query].iterrows(), scores, auc):
            rows.append({'region': row.region, 'row': row.row, 'method': name, 'retrieval': score, 'auc': area})
    pd.DataFrame(rows).to_csv(out / 'acoustic_predictions.csv', index=False)
    return {'results': result, 'scope': 'Four regions, eight original reference and eight query events per region.'}


def bedload(out, directory=None):
    import pandas as pd
    implementation = module('bedload_v11', ROOT / 'experiments/bedload/candidate_v11_pooled_134_nested_cv/run_v11_pooled_nested_cv.py')
    data = pd.read_csv(ROOT / 'examples/bedload_paired_sample.csv')
    data['improvement'] = data.mae_log10_base - data.mae_log10_candidate
    data.to_csv(out / 'bedload_paired_results.csv', index=False)
    result = {'statistics': implementation.paired_site_statistics(data.improvement.to_numpy(), seed=20260716,
            bootstrap_count=1000, permutation_count=1000),
            'scope': 'Thirty real paired site errors; statistics only, no retraining of the 134-site experiment.'}
    if directory is not None:
        from threadpoolctl import threadpool_limits
        frame = implementation.add_features(implementation.load_pooled_rows(
            directory / 'observations.xlsx', directory / 'pooled/pooled_outer_fold_manifest.csv'))
        train_sites = sorted(frame.loc[frame.outer_fold != 0, 'River_Name'].unique())[:16]
        test_sites = sorted(frame.loc[frame.outer_fold == 0, 'River_Name'].unique())[:4]
        protocol = json.loads((ROOT / 'experiments/bedload/protocol/v11/frozen_protocol_v11.json').read_text())
        with threadpool_limits(limits=1):
            predictions, audit = implementation.run_outer_fold(
                frame[frame.River_Name.isin(train_sites)], frame[frame.River_Name.isin(test_sites)], protocol, 0)
        predictions.to_csv(out / 'bedload_model_predictions.csv', index=False)
        (out / 'bedload_nested_selection.json').write_text(json.dumps(audit, indent=2))
        result['model_smoke'] = {'train_sites': train_sites, 'test_sites': test_sites,
            'metrics': implementation.prediction_summary(predictions, predictions.candidate_prediction.to_numpy()),
            'scope': '20 sites selected by name within frozen outer folds; original Ridge grid, 18 HGB capacities, and 4/3 nested splits. Runtime check only.'}
    return result


def salt(out, directory):
    import numpy as np
    import pandas as pd
    summary = pd.read_csv(ROOT / 'examples/salt_metrics.csv').groupby('model').macro_nmae.agg(['mean', 'count'])
    summary.to_csv(out / 'salt_metric_summary.csv')
    result = {'archived_metrics': summary.reset_index().to_dict('records'),
              'scope': 'Two archived seeds; this aggregation is not a model rerun.'}
    if directory is not None:
        sys.path.insert(0, str(ROOT / 'experiments/salt_cavern_geomech_ai/src'))
        from salt_cavern_geomech_ai.scalar_419_candidate import _read_rows, _matrix, physics_features, _extra_trees
        from salt_cavern_geomech_ai.scalar_419_benchmark import assign_neighbor_component_groups
        rows = _read_rows(directory / 'train.csv') + _read_rows(directory / 'test.csv')
        groups = np.asarray(assign_neighbor_component_groups(rows))
        selected = sorted(set(groups))[:12]
        fit = np.isin(groups, selected[:8])
        test = np.isin(groups, selected[8:])
        raw, targets = _matrix(rows)
        features = physics_features(raw)
        exports = []
        for target, y in targets.items():
            model = _extra_trees(20260741)
            model.set_params(n_jobs=1)
            model.fit(features[fit], y[fit])
            prediction = model.predict(features[test])
            for index, value in zip(np.flatnonzero(test), prediction):
                exports.append({'source_row_index': int(index), 'group': int(groups[index]),
                    'target': target, 'truth': float(y[index]), 'prediction': float(value)})
        pd.DataFrame(exports).to_csv(out / 'salt_predictions.csv', index=False)
        result['model_smoke'] = {'train_groups': list(map(int, selected[:8])), 'test_groups': list(map(int, selected[8:])),
            'train_rows': int(fit.sum()), 'test_rows': int(test.sum()),
            'scope': 'Physics descriptors and original ExtraTrees settings on 12 real groups; not the frozen five-fold protocol.'}
    return result


def rq3(out):
    import pandas as pd
    from aiproblem_founder.benchmark_agent.r5_stats import bootstrap_mean_ci, _exact_sign_test, summarise_r5
    summarise_r5(generations_path=ROOT / 'examples/rq3_generations.jsonl',
        scores_path=ROOT / 'examples/rq3_judge_scores.jsonl', output_dir=out / 'rq3_evaluation')
    data = pd.read_csv(ROOT / 'examples/rq3_model_effects.csv')
    values = data.dual_judge_effect.tolist()
    return {'models': data.model.tolist(), 'mean_ci': bootstrap_mean_ci(values, seed=20260716),
            'sign_test': _exact_sign_test(values),
            'scope': 'Six archived model-level effects; bootstrap over models, not the paper question-level hierarchy.',
            'evaluation_example': 'rq3_evaluation contains the original evaluator output for two real items, four conditions, and two judges.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--salt-data', type=Path, help='Materialized train.csv/test.csv; enables the salt model run')
    parser.add_argument('--bedload-data', type=Path, help='Prepared workbook and pooled folds; enables a 20-site nested model run')
    args = parser.parse_args()
    if args.salt_data:
        for name in ['train.csv', 'test.csv']:
            if not (args.salt_data / name).is_file():
                raise FileNotFoundError(f'Missing salt input: {name}')
    if args.bedload_data:
        for name in ['observations.xlsx', 'pooled/pooled_outer_fold_manifest.csv']:
            if not (args.bedload_data / name).is_file():raise FileNotFoundError(f'Missing bedload input: {name}')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = {'sample_only': True, 'status': 'running', 'experiments': {}}
    def save():
        (args.output_dir / 'results.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    save()
    try:
        for name, run in [('micropile', micropile), ('acoustic', acoustic), ('bedload', lambda out: bedload(out, args.bedload_data)),
                          ('salt', lambda out: salt(out, args.salt_data)), ('rq3', rq3)]:
            print(f'Running {name}', flush=True)
            results['experiments'][name] = run(args.output_dir)
            save()
        results['status'] = 'completed'
        save()
    except BaseException:
        results['status'] = 'failed'
        save()
        raise
    print(f'Completed: {args.output_dir}')


if __name__ == '__main__':
    safe_main(main)
