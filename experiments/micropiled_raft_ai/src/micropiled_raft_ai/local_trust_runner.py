from __future__ import annotations

import hashlib
import json
import platform
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .candidate import fit_predict_candidate, project_nonnegative_monotone
from .data import json_ready, sha256_file
from .models import TARGET_COLUMN, epr_moga_predict
from .protocol import curve_metrics, load_protocol_inputs


GATE_NAME = "crossfitted_local_trust_epr_residual"
RESIDUAL_NAME = "epr_residual_catboost_projected"
EPR_NAME = "epr_moga_projected"
GEOMETRY_COLUMNS = [
    "d_over_b",
    "l_over_b",
    "n_piles",
    "s_over_b",
    "ks",
    "t_over_b",
]


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _curve_descriptors(frame: pd.DataFrame) -> pd.DataFrame:
    nunique = frame.groupby("curve_id")[GEOMETRY_COLUMNS].nunique()
    if (nunique > 1).any().any():
        raise ValueError("Geometry changes within a curve")
    return (
        frame.groupby("curve_id", sort=True)[GEOMETRY_COLUMNS]
        .first()
        .reset_index()
    )


def _route_curves(
    train: pd.DataFrame,
    test: pd.DataFrame,
    benefits: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    train_desc = _curve_descriptors(train).merge(
        benefits[["curve_id", "oof_benefit_epr_minus_residual"]],
        on="curve_id",
        how="inner",
        validate="one_to_one",
    )
    test_desc = _curve_descriptors(test)
    if len(train_desc) != train["curve_id"].nunique():
        raise ValueError("OOF gate evidence does not cover every training curve")
    median = train_desc[GEOMETRY_COLUMNS].median().to_numpy(dtype=float)
    q75 = train_desc[GEOMETRY_COLUMNS].quantile(0.75).to_numpy(dtype=float)
    q25 = train_desc[GEOMETRY_COLUMNS].quantile(0.25).to_numpy(dtype=float)
    scale = q75 - q25
    scale[scale <= 0] = 1.0
    train_x = (train_desc[GEOMETRY_COLUMNS].to_numpy(dtype=float) - median) / scale
    test_x = (test_desc[GEOMETRY_COLUMNS].to_numpy(dtype=float) - median) / scale
    pairwise_train = np.linalg.norm(train_x[:, None, :] - train_x[None, :, :], axis=2)
    np.fill_diagonal(pairwise_train, np.inf)
    train_nearest = pairwise_train.min(axis=1)
    support_threshold = float(np.quantile(train_nearest, 0.95))
    pairwise_test = np.linalg.norm(test_x[:, None, :] - train_x[None, :, :], axis=2)
    k = min(5, len(train_desc))
    rows = []
    for index, curve_id in enumerate(test_desc["curve_id"]):
        neighbours = np.argsort(pairwise_test[index])[:k]
        local = train_desc.iloc[neighbours]
        local_benefit = local["oof_benefit_epr_minus_residual"].to_numpy(dtype=float)
        nearest_distance = float(pairwise_test[index, neighbours[0]])
        supported = nearest_distance <= support_threshold
        positive_count = int(np.count_nonzero(local_benefit > 0))
        use_residual = bool(
            supported and positive_count >= min(4, k) and local_benefit.mean() > 0
        )
        rows.append(
            {
                "curve_id": curve_id,
                "selected_expert": RESIDUAL_NAME if use_residual else EPR_NAME,
                "in_geometric_support": supported,
                "nearest_distance": nearest_distance,
                "support_threshold": support_threshold,
                "neighbor_count": k,
                "positive_benefit_neighbors": positive_count,
                "mean_neighbor_oof_benefit": float(local_benefit.mean()),
                "neighbor_curve_ids": "|".join(local["curve_id"].astype(str)),
            }
        )
    audit = {
        "geometry_columns": GEOMETRY_COLUMNS,
        "robust_median": median.tolist(),
        "robust_iqr": scale.tolist(),
        "support_threshold_q95_training_nearest_neighbor": support_threshold,
        "k_neighbors": k,
        "required_positive_neighbors": min(4, k),
    }
    return pd.DataFrame(rows), audit


def _training_oof_benefits(
    train: pd.DataFrame,
    parameters: dict[str, Any],
    *,
    seed: int,
    thread_count: int,
) -> pd.DataFrame:
    parts = []
    splitter = GroupKFold(n_splits=4)
    groups = train["curve_id"].to_numpy()
    for fold_index, (fit_index, validation_index) in enumerate(
        splitter.split(train, groups=groups)
    ):
        fit = train.iloc[fit_index]
        validation = train.iloc[validation_index]
        residual = fit_predict_candidate(
            "epr_residual_catboost",
            parameters,
            fit,
            validation,
            seed=seed + fold_index,
            thread_count=thread_count,
        )
        residual = project_nonnegative_monotone(validation, residual)
        epr = project_nonnegative_monotone(validation, epr_moga_predict(validation))
        residual_curves, _ = curve_metrics(validation, residual)
        epr_curves, _ = curve_metrics(validation, epr)
        local = epr_curves[["curve_id", "nrmse"]].merge(
            residual_curves[["curve_id", "nrmse"]],
            on="curve_id",
            suffixes=("_epr", "_residual"),
            validate="one_to_one",
        )
        local["oof_benefit_epr_minus_residual"] = (
            local["nrmse_epr"] - local["nrmse_residual"]
        )
        local["inner_fold"] = fold_index
        parts.append(local)
    result = pd.concat(parts, ignore_index=True)
    if result["curve_id"].nunique() != train["curve_id"].nunique():
        raise ValueError("Training OOF predictions are incomplete")
    return result


def run_local_trust_gate(
    *,
    dataset_path: Path,
    fold_manifest_path: Path,
    data_manifest_path: Path,
    base_run_root: Path,
    protocol: str,
    output_root: Path,
    seed: int,
    thread_count: int,
) -> dict[str, Any]:
    if protocol not in {"repeated", "source_holdout"}:
        raise ValueError(f"Unknown protocol: {protocol}")
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    output_root.mkdir(parents=True)
    failure_ledger = output_root / "failure_ledger.jsonl"
    failure_ledger.write_text("")
    try:
        frame, manifest = load_protocol_inputs(dataset_path, fold_manifest_path)
        if (base_run_root / "failure_ledger.jsonl").stat().st_size != 0:
            raise ValueError("Base run has a non-empty failure ledger")
        base_config = json.loads((base_run_root / "run_config.json").read_text())
        if base_config["dataset_sha256"] != sha256_file(dataset_path):
            raise ValueError("Base run dataset hash mismatch")
        if base_config["fold_manifest_sha256"] != sha256_file(fold_manifest_path):
            raise ValueError("Base run fold-manifest hash mismatch")
        base_predictions = pd.read_csv(base_run_root / "predictions.csv")
        selection = json.loads((base_run_root / "selection_ledger.json").read_text())
        if protocol == "repeated":
            folds = [
                fold
                for fold in manifest["repeated_source_stratified_curve_folds"]
                if int(fold["seed"]) == seed
            ]
            xgb_name = "xgboost"
        else:
            folds = manifest["source_holdout_folds"]
            xgb_name = "xgboost_projected"
        if len(folds) not in {3, 5}:
            raise ValueError("Unexpected outer-fold count")
        prediction_parts = []
        decision_parts = []
        oof_parts = []
        gate_audits = []
        for fold_index, fold in enumerate(folds):
            train = frame[frame["curve_id"].isin(fold["train_curves"])].copy()
            test = frame[frame["curve_id"].isin(fold["test_curves"])].copy()
            matches = [
                row
                for row in selection
                if row["outer_fold"] == fold["fold_id"]
                and row["method"] == "epr_residual_catboost"
            ]
            if len(matches) != 1:
                raise ValueError(f"Missing frozen residual selection for {fold['fold_id']}")
            parameters = matches[0]["selected_parameters"]
            benefits = _training_oof_benefits(
                train,
                parameters,
                seed=seed + fold_index * 10_000,
                thread_count=thread_count,
            )
            benefits["outer_fold"] = fold["fold_id"]
            oof_parts.append(benefits)
            decisions, audit = _route_curves(train, test, benefits)
            decisions["outer_fold"] = fold["fold_id"]
            decision_parts.append(decisions)
            gate_audits.append({"outer_fold": fold["fold_id"], **audit})
            local_base = base_predictions[base_predictions["outer_fold"] == fold["fold_id"]]
            model_predictions = {}
            for model_name in (EPR_NAME, RESIDUAL_NAME, xgb_name):
                local = local_base[local_base["model"] == model_name][
                    ["curve_id", "se_over_b", "prediction"]
                ]
                if len(local) != len(test):
                    raise ValueError(
                        f"Incomplete {model_name} base predictions in {fold['fold_id']}"
                    )
                aligned = test[["curve_id", "se_over_b"]].merge(
                    local,
                    on=["curve_id", "se_over_b"],
                    how="left",
                    validate="one_to_one",
                )
                model_predictions[model_name] = aligned["prediction"].to_numpy(dtype=float)
            selected = decisions.set_index("curve_id")["selected_expert"]
            use_residual = test["curve_id"].map(selected).eq(RESIDUAL_NAME).to_numpy()
            model_predictions[GATE_NAME] = np.where(
                use_residual,
                model_predictions[RESIDUAL_NAME],
                model_predictions[EPR_NAME],
            )
            for model_name, prediction in model_predictions.items():
                part = test[
                    ["curve_id", "source_campaign", "se_over_b", TARGET_COLUMN]
                ].copy()
                part["prediction"] = prediction
                part["outer_fold"] = fold["fold_id"]
                part["model"] = model_name
                prediction_parts.append(part)

        predictions = pd.concat(prediction_parts, ignore_index=True)
        decisions = pd.concat(decision_parts, ignore_index=True)
        oof_benefits = pd.concat(oof_parts, ignore_index=True)
        model_names = sorted(predictions["model"].unique())
        metrics: dict[str, Any] = {"seed": seed, "models": {}}
        source_metrics: dict[str, Any] = {}
        per_curve_parts = []
        for model_name in model_names:
            local = predictions[predictions["model"] == model_name]
            evaluated = frame.merge(
                local[["curve_id", "se_over_b", "prediction"]],
                on=["curve_id", "se_over_b"],
                how="inner",
                validate="one_to_one",
            )
            if len(evaluated) != len(frame):
                raise ValueError(f"Incomplete gated predictions for {model_name}")
            per_curve, summary = curve_metrics(
                evaluated, evaluated["prediction"].to_numpy(dtype=float)
            )
            per_curve["model"] = model_name
            per_curve_parts.append(per_curve)
            metrics["models"][model_name] = summary
            source_metrics[model_name] = {}
            for source, source_frame in evaluated.groupby("source_campaign"):
                _, source_summary = curve_metrics(
                    source_frame, source_frame["prediction"].to_numpy(dtype=float)
                )
                source_metrics[model_name][source] = source_summary
        per_curve = pd.concat(per_curve_parts, ignore_index=True)
        strongest_baseline = min(
            [EPR_NAME, xgb_name],
            key=lambda name: metrics["models"][name]["curve_macro_nrmse"],
        )
        source_deltas = {
            source: float(
                source_metrics[GATE_NAME][source]["curve_macro_nrmse"]
                - source_metrics[strongest_baseline][source]["curve_macro_nrmse"]
            )
            for source in sorted(frame["source_campaign"].unique())
        }
        candidate_value = metrics["models"][GATE_NAME]["curve_macro_nrmse"]
        baseline_value = metrics["models"][strongest_baseline]["curve_macro_nrmse"]
        comparison = {
            "protocol": protocol,
            "seed": seed,
            "candidate": GATE_NAME,
            "candidate_metrics": metrics["models"][GATE_NAME],
            "strongest_baseline": strongest_baseline,
            "strongest_baseline_metrics": metrics["models"][strongest_baseline],
            "absolute_nrmse_improvement": baseline_value - candidate_value,
            "relative_nrmse_improvement": (baseline_value - candidate_value) / baseline_value,
            "source_nrmse_deltas_candidate_minus_baseline": source_deltas,
            "source_safety_gate_pass": all(delta <= 1e-12 for delta in source_deltas.values()),
            "routed_to_residual_curves": int((decisions["selected_expert"] == RESIDUAL_NAME).sum()),
            "routed_to_epr_curves": int((decisions["selected_expert"] == EPR_NAME).sum()),
            "ranking": sorted(
                [{"model": name, **value} for name, value in metrics["models"].items()],
                key=lambda row: row["curve_macro_nrmse"],
            ),
        }
        run_config = {
            "protocol": protocol,
            "seed": seed,
            "thread_count": thread_count,
            "dataset_path": str(dataset_path),
            "dataset_sha256": sha256_file(dataset_path),
            "fold_manifest_path": str(fold_manifest_path),
            "fold_manifest_sha256": sha256_file(fold_manifest_path),
            "data_manifest_path": str(data_manifest_path),
            "data_manifest_sha256": sha256_file(data_manifest_path),
            "base_run_root": str(base_run_root),
            "base_run_config_sha256": sha256_file(base_run_root / "run_config.json"),
            "source_hash": _source_hash(),
            "python": sys.version,
            "platform": platform.platform(),
            "gpu_isolation": "CPU-only local-trust gate; CUDA not used",
        }
        recommendations = pd.DataFrame(
            [
                {
                    "candidate": GATE_NAME,
                    "claim_status": "promising_but_needs_modeling",
                    "next_gate": "five-seed aggregate and untouched field validation",
                }
            ]
        )
        predictions.to_csv(output_root / "predictions.csv", index=False)
        per_curve.to_csv(output_root / "per_curve_metrics.csv", index=False)
        decisions.to_csv(output_root / "gate_decisions.csv", index=False)
        oof_benefits.to_csv(output_root / "training_oof_benefits.csv", index=False)
        recommendations.to_csv(output_root / "recommendations.csv", index=False)
        (output_root / "gate_audits.json").write_text(
            json.dumps(json_ready(gate_audits), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "metrics.json").write_text(
            json.dumps(json_ready({"models": metrics["models"], "source_metrics": source_metrics}), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "sota_comparison.json").write_text(
            json.dumps(json_ready(comparison), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "run_config.json").write_text(
            json.dumps(json_ready(run_config), indent=2, sort_keys=True) + "\n"
        )
        return comparison
    except Exception as error:
        with failure_ledger.open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        raise
