"""Test whether SE adds out-of-sample information beyond density and spectral rank."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = PROJECT_ROOT / "data" / "results" / "tensor_math"
INPUT_PATH = RESULT_DIR / "safety_valve_selector_control.json"
JSON_PATH = RESULT_DIR / "se_incremental_information.json"
CSV_PATH = RESULT_DIR / "se_incremental_information_summary.csv"

CONDITIONS = ["eps015", "L20", "L15", "L10"]
BASELINE_FEATURES = ["density", "r_spectral"]
AUGMENTED_FEATURES = ["density", "r_spectral", "se"]
PERMUTATIONS = 5_000
RANDOM_SEED = 20_260_813


def _matrix(rows: list[dict], features: list[str]) -> np.ndarray:
    return np.asarray([[float(row[name]) for name in features] for row in rows])


def _fit_predict(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray
) -> tuple[np.ndarray, dict]:
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0, ddof=0)
    scale = np.where(scale > 0, scale, 1.0)
    train_z = (train_x - mean) / scale
    test_z = (test_x - mean) / scale
    design = np.column_stack([np.ones(len(train_z)), train_z])
    coefficients = np.linalg.lstsq(design, train_y, rcond=None)[0]
    prediction = np.column_stack([np.ones(len(test_z)), test_z]) @ coefficients
    return prediction, {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coefficients": coefficients.tolist(),
    }


def _metrics(y: np.ndarray, prediction: np.ndarray) -> dict:
    residual = y - prediction
    sse = float(np.sum(residual ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2_oos": float(1.0 - sse / sst) if sst > 0 else 0.0,
    }


def grouped_cross_validate(
    rows: list[dict], group_key: str, baseline_features: list[str],
    augmented_features: list[str],
) -> dict:
    groups = sorted({str(row[group_key]) for row in rows})
    all_ids: list[str] = []
    all_y: list[float] = []
    all_baseline: list[float] = []
    all_augmented: list[float] = []
    folds = []
    for group in groups:
        train = [row for row in rows if str(row[group_key]) != group]
        test = [row for row in rows if str(row[group_key]) == group]
        if not train or not test:
            raise ValueError(f"group {group!r} does not define a valid holdout")
        train_y = np.asarray([float(row["response"]) for row in train])
        test_y = np.asarray([float(row["response"]) for row in test])
        baseline_prediction, baseline_fit = _fit_predict(
            _matrix(train, baseline_features), train_y, _matrix(test, baseline_features)
        )
        augmented_prediction, augmented_fit = _fit_predict(
            _matrix(train, augmented_features), train_y, _matrix(test, augmented_features)
        )
        all_ids.extend(str(row["id"]) for row in test)
        all_y.extend(test_y.tolist())
        all_baseline.extend(baseline_prediction.tolist())
        all_augmented.extend(augmented_prediction.tolist())
        folds.append({
            "group": group,
            "n_train": len(train),
            "n_test": len(test),
            "baseline": _metrics(test_y, baseline_prediction),
            "augmented": _metrics(test_y, augmented_prediction),
            "baseline_scaler": {
                "mean": baseline_fit["mean"], "scale": baseline_fit["scale"]
            },
            "augmented_scaler": {
                "mean": augmented_fit["mean"], "scale": augmented_fit["scale"]
            },
        })
    y = np.asarray(all_y)
    baseline = np.asarray(all_baseline)
    augmented = np.asarray(all_augmented)
    baseline_metrics = _metrics(y, baseline)
    augmented_metrics = _metrics(y, augmented)
    return {
        "group_key": group_key,
        "ids": all_ids,
        "observed": all_y,
        "baseline_predictions": all_baseline,
        "augmented_predictions": all_augmented,
        "baseline": baseline_metrics,
        "augmented": augmented_metrics,
        "delta_rmse": baseline_metrics["rmse"] - augmented_metrics["rmse"],
        "folds": folds,
    }


def conditional_permute_feature(
    baseline: np.ndarray, feature: np.ndarray, groups: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones(len(baseline)), baseline])
    coefficients = np.linalg.lstsq(design, feature, rcond=None)[0]
    fitted = design @ coefficients
    residuals = feature - fitted
    permuted_residuals = residuals.copy()
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        permuted_residuals[indices] = rng.permutation(residuals[indices])
    return fitted + permuted_residuals, fitted, residuals


def conditional_permutation_cv(
    rows: list[dict], group_key: str, permutations: int, seed: int,
) -> dict:
    groups = sorted({str(row[group_key]) for row in rows})
    rng = np.random.default_rng(seed)
    observed = grouped_cross_validate(
        rows, group_key, BASELINE_FEATURES, AUGMENTED_FEATURES
    )
    null_deltas = np.empty(permutations, dtype=float)
    for repeat in range(permutations):
        all_y = []
        baseline_predictions = []
        augmented_predictions = []
        for group in groups:
            train = [dict(row) for row in rows if str(row[group_key]) != group]
            test = [row for row in rows if str(row[group_key]) == group]
            train_baseline = _matrix(train, BASELINE_FEATURES)
            train_se = np.asarray([float(row["se"]) for row in train])
            train_cell_lines = np.asarray([str(row["cell_line"]) for row in train])
            permuted_se, _, _ = conditional_permute_feature(
                train_baseline, train_se, train_cell_lines, rng
            )
            for row, value in zip(train, permuted_se):
                row["se"] = float(value)
            train_y = np.asarray([float(row["response"]) for row in train])
            test_y = np.asarray([float(row["response"]) for row in test])
            baseline_prediction, _ = _fit_predict(
                train_baseline, train_y, _matrix(test, BASELINE_FEATURES)
            )
            augmented_prediction, _ = _fit_predict(
                _matrix(train, AUGMENTED_FEATURES), train_y,
                _matrix(test, AUGMENTED_FEATURES),
            )
            all_y.extend(test_y.tolist())
            baseline_predictions.extend(baseline_prediction.tolist())
            augmented_predictions.extend(augmented_prediction.tolist())
        y = np.asarray(all_y)
        baseline_rmse = _metrics(y, np.asarray(baseline_predictions))["rmse"]
        augmented_rmse = _metrics(y, np.asarray(augmented_predictions))["rmse"]
        null_deltas[repeat] = baseline_rmse - augmented_rmse
    observed_delta = float(observed["delta_rmse"])
    p_value = float((1 + np.sum(null_deltas >= observed_delta)) / (permutations + 1))
    return {
        "observed": observed,
        "permutations": permutations,
        "seed": seed,
        "null_delta_rmse": null_deltas.tolist(),
        "null_mean_delta_rmse": float(null_deltas.mean()),
        "null_q025_delta_rmse": float(np.quantile(null_deltas, 0.025)),
        "null_q975_delta_rmse": float(np.quantile(null_deltas, 0.975)),
        "one_sided_p": p_value,
    }


def _condition_rows(condition: dict) -> list[dict]:
    rows = []
    for item in condition["items"]:
        row = dict(item)
        row["response"] = float(item["benefit"]) / float(item["cost"])
        rows.append(row)
    return rows


def analyze_condition(condition: dict, permutations: int = PERMUTATIONS) -> dict:
    rows = _condition_rows(condition)
    loco = conditional_permutation_cv(
        rows, "cell_line", permutations, RANDOM_SEED
    )
    loro = grouped_cross_validate(
        rows, "label", BASELINE_FEATURES, AUGMENTED_FEATURES
    )
    fold_deltas = [
        fold["baseline"]["rmse"] - fold["augmented"]["rmse"]
        for fold in loco["observed"]["folds"]
    ]
    se_ids = set(condition["selectors"]["se"]["selected_ids"])
    density_ids = set(condition["selectors"]["density"]["selected_ids"])
    consistent_loco = all(delta > 0 for delta in fold_deltas)
    support = (
        loco["observed"]["delta_rmse"] > 0
        and consistent_loco
        and loco["one_sided_p"] < 0.05
        and loro["delta_rmse"] >= 0
    )
    return {
        "condition": condition["condition"],
        "n": len(rows),
        "response": "fit benefit per added rank",
        "baseline_features": BASELINE_FEATURES,
        "augmented_features": AUGMENTED_FEATURES,
        "loco": loco,
        "loro": loro,
        "loco_fold_delta_rmse": fold_deltas,
        "loco_direction_consistent": consistent_loco,
        "se_density_selection_identical": se_ids == density_ids,
        "supports_incremental_information": support,
    }


def write_outputs(results: list[dict]) -> None:
    JSON_PATH.write_text(json.dumps({
        "analysis": "SE incremental information beyond density and spectral rank",
        "permutations": PERMUTATIONS,
        "seed": RANDOM_SEED,
        "conditions": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    for result in results:
        for scheme, data in [
            ("LOCO", result["loco"]["observed"]),
            ("LORO", result["loro"]),
        ]:
            rows.append({
                "condition": result["condition"],
                "scheme": scheme,
                "n": result["n"],
                "baseline_rmse": data["baseline"]["rmse"],
                "augmented_rmse": data["augmented"]["rmse"],
                "delta_rmse": data["delta_rmse"],
                "baseline_mae": data["baseline"]["mae"],
                "augmented_mae": data["augmented"]["mae"],
                "baseline_r2_oos": data["baseline"]["r2_oos"],
                "augmented_r2_oos": data["augmented"]["r2_oos"],
                "permutation_p": result["loco"]["one_sided_p"] if scheme == "LOCO" else "",
                "consistent_loco": result["loco_direction_consistent"],
                "selection_identical": result["se_density_selection_identical"],
                "supports_incremental_information": result["supports_incremental_information"],
            })
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    payload = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    by_name = {condition["condition"]: condition for condition in payload["conditions"]}
    results = [analyze_condition(by_name[name]) for name in CONDITIONS]
    write_outputs(results)
    for result in results:
        loco = result["loco"]
        loro = result["loro"]
        print(
            f"{result['condition']}: LOCO delta RMSE="
            f"{loco['observed']['delta_rmse']:.4f}, p={loco['one_sided_p']:.4f}, "
            f"folds={result['loco_fold_delta_rmse']}, "
            f"LORO delta={loro['delta_rmse']:.4f}, "
            f"support={result['supports_incremental_information']}"
        )
    print(f"Saved {JSON_PATH}")
    print(f"Saved {CSV_PATH}")


if __name__ == "__main__":
    main()
