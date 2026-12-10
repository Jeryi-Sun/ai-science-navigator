"""Recalculate the manuscript's principal numerical results from the companion data (Python 3.10+)."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import mean


def read(data, name):
    with (data / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def landscape(data):
    public = read(data, "progress/records.csv")
    if len({r["item_id"] for r in public}) != len(public):
        raise ValueError("Duplicate public record")
    initial = Counter()
    for row in public + read(data, "landscape/withheld_readiness_counts.csv"):
        n = int(row.get("n", 1))
        initial["assessed"] += n
        initial["ready_A_or_B"] += n * (row["readiness"] in {"A", "B"})
        initial["feedback_below_3"] += n * (int(row["FB"]) < 3)
        initial["enabling_first"] += n * (row["route"] == "model_path_requires_enabling_conditions")
    counts, matrix, types = Counter(), Counter(), Counter()
    for row in public + read(data, "progress/withheld_counts.csv"):
        n = int(row.get("n", 1))
        if row["exclusion"]:
            counts["excluded_progress"] += n
            continue
        ai, general = int(row["ai"]), int(row["general"])
        matrix[ai, general] += n
        counts["paired_progress"] += n
        if row["question_type"] not in {"missing", "invalid"}:
            types[row["question_type"]] += n
        limited = row["readiness"] in {"A", "B"} and ai <= 3
        candidate = limited and general <= 3
        if candidate != (row["joint_candidate"] == "yes"):
            raise ValueError("Candidate decision differs from manuscript thresholds")
        counts["limited_ai_progress"] += n * limited
        counts["major_general_progress"] += n * (limited and general >= 4)
        counts["joint_candidates"] += n * candidate
        counts["annotated_candidates"] += n * (candidate and row["annotated"] == "1")
        if row["contribution"] in {"direct", "partial"}:
            counts["supported"] += n
            counts[row["contribution"]] += n
    expected = {
        (int(r["ai"]), int(r["general"])): int(r["n"]) for r in read(data, "progress/joint_matrix.csv")
    }
    if any(matrix[k] != v for k, v in expected.items()):
        raise ValueError("Paired progress matrix differs from its archived tabulation")
    return {
        "initial_assessments": dict(initial),
        "reviewed_progress": dict(counts),
        "S2_valid_type_and_paired": sum(types.values()),
    }


def blinded_review(data):
    by_question = defaultdict(list)
    for vote in read(data, "blind_review/ratings.csv"):
        by_question[vote["blind_id"]].append(vote)
    names = ("start", "worth_pursuing", "do_not_prioritize", "verifiable", "direct")
    totals = {group: Counter() for group in ("screened", "control")}
    strata = defaultdict(list)
    for votes in by_question.values():
        if len({v["reviewer"] for v in votes}) != 2 or len(votes) != 2:
            raise ValueError("Expected two reviewers per question")
        group, field = votes[0]["group"], votes[0]["field"]
        flags = (
            all(v["decision"] == "start" for v in votes),
            all(v["decision"] in {"start", "conditions_first"} for v in votes),
            all(v["decision"] == "do_not_prioritize" for v in votes),
            all(v["four_week_result"] == "verifiable" for v in votes),
            all(v["direct_answer"] == "direct" for v in votes),
        )
        totals[group].update(dict(zip(names, flags)))
        # Orient all endpoints so a larger screened-minus-control contrast is favourable.
        strata[field].append(
            tuple(-int(x) if k == "do_not_prioritize" else int(x) for k, x in zip(names, flags))
        )
    if len(strata) != 2 or any(len(values) != 18 for values in strata.values()):
        raise ValueError("Expected two 18-question domains")
    directions = sum(
        (totals["screened"][k] - totals["control"][k]) * (-1 if k == "do_not_prioritize" else 1) > 0
        for k in names
    )
    distributions = []
    for vectors in strata.values():
        all_totals = tuple(map(sum, zip(*vectors)))
        frequencies = Counter()
        for chosen in combinations(vectors, 9):
            selected = map(sum, zip(*chosen))
            frequencies[tuple(2 * s - t for s, t in zip(selected, all_totals))] += 1
        distributions.append(frequencies)
    left, right = distributions
    extreme = sum(
        n * m
        for v, n in left.items()
        for w, m in right.items()
        if sum(x + y > 0 for x, y in zip(v, w)) >= directions
    )
    return {
        "n_questions": len(by_question),
        "counts": totals,
        "favourable_endpoints": directions,
        "exploratory_one_sided_exact_p": extreme / (comb(18, 9) ** 2),
    }


def holm(raw):
    order = sorted(raw, key=raw.get)
    adjusted = {}
    running = 0.0
    for index, key in enumerate(order):
        running = max(running, (len(order) - index) * raw[key])
        adjusted[key] = min(1.0, running)
    return adjusted


def planning(data):
    pairs = read(data, "planning/proposal_pairs.csv")
    reviewed = [r for r in pairs if r["human_override"] == "True"]
    endpoints = {}
    for endpoint in ("feasibility", "actionability"):
        col = endpoint + "_score"
        scores = [int(r[col]) for r in pairs]
        final = [int(r[col]) for r in reviewed]
        prior = [(v > 0) - (v < 0) for v in (float(r["proxy_" + col]) for r in reviewed)]
        agreement = sum(x == y for x, y in zip(final, prior))
        observed = agreement / len(reviewed)
        expected = sum(final.count(v) * prior.count(v) for v in (-1, 0, 1)) / len(reviewed) ** 2
        endpoints[endpoint] = {
            "wins": scores.count(1),
            "ties": scores.count(0),
            "losses": scores.count(-1),
            "preference": mean(scores),
            "agreed": agreement,
            "kappa": (observed - expected) / (1 - expected),
        }
    by_condition = defaultdict(lambda: defaultdict(list))
    for r in read(data, "planning/startup_predictions.csv"):
        by_condition[r["model"], r["condition"]][r["actual_readiness"]].append(
            r["predicted_readiness"] == r["actual_readiness"]
        )
    balanced = {
        key: mean(mean(values) for values in classes.values()) for key, classes in by_condition.items()
    }
    models = sorted({r["generator"] for r in pairs})
    prec = mean(balanced[m, "E2"] - balanced[m, "E0"] for m in models)
    inference = next(
        r
        for r in read(data, "planning/readiness_inference.csv")
        if r["model_count"] == "6"
        and r["metric"] == "readiness_balanced_accuracy"
        and r["comparison"] == "E2_minus_E0"
    )
    if abs(prec - float(inference["mean"])) > 1e-10:
        raise ValueError("Balanced accuracy differs from archived per-question inference")
    by_model = defaultdict(list)
    for r in read(data, "planning/executability.csv"):
        by_model[r["model"], r["condition"]].append(float(r["normalized_executability"]))
    contrasts, raw_p = {}, {}
    for control in ("E0", "E1", "E3"):
        effects = [mean(by_model[m, "E2"]) - mean(by_model[m, control]) for m in models]
        key = "E2_minus_" + control
        contrasts[key] = mean(effects)
        n = sum(e != 0 for e in effects)
        smaller = min(sum(e < 0 for e in effects), sum(e > 0 for e in effects))
        raw_p[key] = min(1.0, 2 * sum(comb(n, i) for i in range(smaller + 1)) / 2**n)
    return {
        "proposal_pairs": len(pairs),
        "expert_reviewed": len(reviewed),
        "proposal_outcomes": endpoints,
        "startup_balanced_accuracy_gain": prec,
        "startup_ci95": [float(inference[k]) for k in ("ci95_low", "ci95_high")],
        "startup_holm_p": float(inference["holm_adjusted_model_p"]),
        "executability_contrasts": contrasts,
        "executability_holm_p": holm(raw_p),
    }


def execution(data):
    def comparison(baseline, candidate):
        base, method = mean(baseline), mean(candidate)
        return {
            "baseline": base,
            "method": method,
            "relative_error_reduction_percent": 100 * (1 - method / base),
        }

    curves = read(data, "execution/micropile_curves.csv")
    salt = read(data, "execution/salt_paired_errors.csv")
    rivers = read(data, "execution/bedload_sites.csv")
    sites = defaultdict(dict)
    for r in rivers:
        sites[r["River_Name"]][r["method"]] = float(r["mae_log10"])
    regions = defaultdict(dict)
    for r in read(data, "execution/acoustic_regions.csv"):
        if r["direction"] == "forward":
            regions[r["region"]][r["method"]] = float(r["retrieval"])
    baseline = mean(r["unit"] for r in regions.values())
    method = mean(r["raw"] for r in regions.values())
    family = read(data, "execution/holm_family.csv")
    corrected = holm({r["comparison"]: float(r["p_raw"]) for r in family})
    if any(abs(corrected[r["comparison"]] - float(r["holm_expanded_five"])) > 1e-12 for r in family):
        raise ValueError("Holm adjustment differs from the archived five-comparison family")
    return {
        "micropile": {
            "curves": len(curves),
            **comparison(
                [float(r["nrmse_xgb"]) for r in curves], [float(r["nrmse_local"]) for r in curves]
            ),
        },
        "salt": {
            "records": len(salt),
            "components": len({r["component"] for r in salt}),
            **comparison(
                [float(r["hoa_lightgbm"]) for r in salt], [float(r["physics_extra_trees"]) for r in salt]
            ),
        },
        "bedload": {
            "sites": len(sites),
            **comparison(
                [v["nested_best_published_tabular"] for v in sites.values()],
                [v["candidate_prediction"] for v in sites.values()],
            ),
        },
        "acoustic": {
            "regions": len(regions),
            "unit_direction_accuracy": baseline,
            "scale_preserved_accuracy": method,
            "gain_percentage_points": 100 * (method - baseline),
        },
        "holm_adjusted": corrected,
    }


def reproduce(data):
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["version"] not in {"1.0.0", "1.1.0", "1.1.1", "1.1.2"}:
        raise ValueError("Use a supported manuscript archive")
    results = landscape(data)
    if results["reviewed_progress"] != manifest["counts"]:
        raise ValueError("Computed cohort counts differ from the release manifest")
    return {
        "version": manifest["version"],
        "landscape": results,
        "blinded_review": blinded_review(data),
        "planning": planning(data),
        "execution": execution(data),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Extracted companion dataset directory")
    parser.add_argument("--output", type=Path, help="Write JSON here; default is stdout")
    args = parser.parse_args()
    payload = json.dumps(reproduce(args.data), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
