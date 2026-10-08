"""Budget-matched selector controls for the SE safety valve."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = PROJECT_ROOT / "data" / "results" / "tensor_math"
FIGURE_STUDIO_OUT = PROJECT_ROOT / "figure_studio" / "output"
PAPER_FIGURES = (
    PROJECT_ROOT / "docs" / "DCDS-S 论文撰写" / "论文撰写v3"
    / "v3.7_AIMS" / "figures"
)

STRESS_CONDITIONS = ["eps015", "L20", "L15", "L10"]
R_LARGE = 20
TAU = 4.5
RANDOM_REPEATS = 10_000
RANDOM_SEED = 20_260_813


def _selection_result(selected: list[dict], budget: int) -> dict:
    used = int(sum(item["cost"] for item in selected))
    return {
        "selected_ids": [item["id"] for item in selected],
        "n_selected": len(selected),
        "used_budget": used,
        "unused_budget": int(budget - used),
        "total_benefit": float(sum(item["benefit"] for item in selected)),
    }


def greedy_priority(items: list[dict], budget: int, priority_key: str) -> dict:
    ordered = sorted(items, key=lambda item: (-item[priority_key], item["id"]))
    selected = []
    remaining = budget
    for item in ordered:
        if item["cost"] <= remaining:
            selected.append(item)
            remaining -= item["cost"]
    return _selection_result(selected, budget)


def _greedy_in_order(items: list[dict], budget: int) -> dict:
    selected = []
    remaining = budget
    for item in items:
        if item["cost"] <= remaining:
            selected.append(item)
            remaining -= item["cost"]
    return _selection_result(selected, budget)


def random_selector_distribution(
    items: list[dict], budget: int, repeats: int = RANDOM_REPEATS,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(repeats):
        order = rng.permutation(len(items))
        runs.append(_greedy_in_order([items[index] for index in order], budget))
    return runs


def oracle_knapsack(items: list[dict], budget: int) -> dict:
    # dp[b] stores (benefit, selected tuple) at exact used budget b.
    dp: list[tuple[float, tuple[int, ...]] | None] = [None] * (budget + 1)
    dp[0] = (0.0, ())
    for index, item in enumerate(items):
        cost = int(item["cost"])
        benefit = float(item["benefit"])
        for used in range(budget - cost, -1, -1):
            if dp[used] is None:
                continue
            candidate = (dp[used][0] + benefit, dp[used][1] + (index,))
            target = used + cost
            if dp[target] is None or candidate[0] > dp[target][0] + 1e-12:
                dp[target] = candidate
    best_used, best = max(
        ((used, state) for used, state in enumerate(dp) if state is not None),
        key=lambda pair: (pair[1][0], pair[0]),
    )
    selected = [items[index] for index in best[1]]
    result = _selection_result(selected, budget)
    assert result["used_budget"] == best_used
    return result


def load_inputs() -> tuple[dict, dict]:
    stress = json.loads((RESULT_DIR / "safety_valve_stress_test.json").read_text(encoding="utf-8"))
    source = {}
    for cell_line in ["GM12878", "K562", "IMR90"]:
        payload = json.loads(
            (RESULT_DIR / f"se_safety_valve_{cell_line}.json").read_text(encoding="utf-8")
        )
        for record in payload["all_regions"]:
            source[(cell_line, record["label"])] = record
    return stress, source


def build_items(condition: str, stress: dict, source: dict) -> list[dict]:
    rows = [row for row in stress["window_results"] if row["condition"] == condition]
    items = []
    for row in rows:
        if row["r_spectral"] >= R_LARGE:
            continue
        original = source[(row["cell_line"], row["label"])]
        fit_rank20 = float(original["fit_rank20"])
        items.append({
            "id": f"{row['cell_line']}|{row['label']}",
            "cell_line": row["cell_line"],
            "label": row["label"],
            "cost": int(R_LARGE - row["r_spectral"]),
            "benefit": float(fit_rank20 - row["fit_spectral"]),
            "se": float(row["se"]),
            "density": float(original["density_pct"]),
            "fit_spectral": float(row["fit_spectral"]),
            "fit_rank20": fit_rank20,
            "fit_fixed25": float(row["fit_fixed25"]),
            "r_spectral": int(row["r_spectral"]),
        })
    return items


def se_selection(items: list[dict], budget: int) -> dict:
    selected = [item for item in items if item["se"] > TAU]
    result = _selection_result(selected, budget)
    if result["used_budget"] != budget:
        raise AssertionError("SE selector does not reproduce its prespecified budget")
    return result


def enrich_result(result: dict, items: list[dict], budget: int) -> dict:
    selected_ids = set(result["selected_ids"])
    selected = [item for item in items if item["id"] in selected_ids]
    recoverable = sum(max(item["fit_fixed25"] - item["fit_spectral"], 0.0) for item in selected)
    recovered = sum(
        min(max(item["benefit"], 0.0), max(item["fit_fixed25"] - item["fit_spectral"], 0.0))
        for item in selected
    )
    result = dict(result)
    result.update({
        "budget": budget,
        "gain_per_added_rank": result["total_benefit"] / result["used_budget"] if result["used_budget"] else 0.0,
        "mean_gain_all_windows": result["total_benefit"] / 108.0,
        "mean_gain_selected": result["total_benefit"] / len(selected) if selected else 0.0,
        "recovery_fraction_selected_pct": 100.0 * recovered / recoverable if recoverable > 0 else 0.0,
        "n_positive_benefit": sum(item["benefit"] > 0 for item in selected),
    })
    return result


def analyze_condition(condition: str, stress: dict, source: dict) -> dict:
    items = build_items(condition, stress, source)
    budget = sum(item["cost"] for item in items if item["se"] > TAU)
    se = enrich_result(se_selection(items, budget), items, budget)
    density = enrich_result(greedy_priority(items, budget, "density"), items, budget)
    oracle = enrich_result(oracle_knapsack(items, budget), items, budget)
    random_runs = random_selector_distribution(items, budget)
    random_gains = np.array([run["total_benefit"] for run in random_runs], dtype=float)
    random_used = np.array([run["used_budget"] for run in random_runs], dtype=float)
    percentile = 100.0 * (np.sum(random_gains < se["total_benefit"]) + 0.5 * np.sum(random_gains == se["total_benefit"])) / len(random_gains)
    p_value = (1.0 + np.sum(random_gains >= se["total_benefit"])) / (len(random_gains) + 1.0)
    random_summary = {
        "selector": "random",
        "budget": budget,
        "repeats": len(random_runs),
        "mean_total_benefit": float(random_gains.mean()),
        "std_total_benefit": float(random_gains.std(ddof=1)),
        "median_total_benefit": float(np.median(random_gains)),
        "q025_total_benefit": float(np.quantile(random_gains, 0.025)),
        "q975_total_benefit": float(np.quantile(random_gains, 0.975)),
        "mean_used_budget": float(random_used.mean()),
        "se_percentile": float(percentile),
        "one_sided_p": float(p_value),
    }
    for name, result in [("se", se), ("density", density), ("oracle", oracle)]:
        result["selector"] = name
    return {
        "condition": condition,
        "n_candidates": len(items),
        "budget": budget,
        "items": items,
        "selectors": {"se": se, "density": density, "oracle": oracle, "random": random_summary},
        "random_total_benefits": random_gains.tolist(),
        "comparisons": {
            "se_minus_random_mean": se["total_benefit"] - random_summary["mean_total_benefit"],
            "se_over_random_mean": se["total_benefit"] / random_summary["mean_total_benefit"],
            "se_minus_density": se["total_benefit"] - density["total_benefit"],
            "se_over_density": se["total_benefit"] / density["total_benefit"],
            "se_oracle_efficiency_pct": 100.0 * se["total_benefit"] / oracle["total_benefit"],
        },
    }


def write_outputs(results: list[dict]) -> tuple[Path, Path]:
    json_path = RESULT_DIR / "safety_valve_selector_control.json"
    json_path.write_text(json.dumps({
        "random_repeats": RANDOM_REPEATS,
        "random_seed": RANDOM_SEED,
        "conditions": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = []
    for result in results:
        for name in ["se", "density", "oracle"]:
            row = {"condition": result["condition"], **result["selectors"][name]}
            row.pop("selected_ids", None)
            rows.append(row)
        random = result["selectors"]["random"]
        rows.append({"condition": result["condition"], **random})
    csv_path = RESULT_DIR / "safety_valve_selector_control_summary.csv"
    columns = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path


def make_figure(results: list[dict]) -> Path:
    labels = [result["condition"] for result in results]
    x = np.arange(len(results))
    width = 0.21
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)

    for offset, name, color in [
        (-1.5 * width, "random", "#9E9E9E"),
        (-0.5 * width, "density", "#E69F00"),
        (0.5 * width, "se", "#3F7EAB"),
        (1.5 * width, "oracle", "#2A9D8F"),
    ]:
        values = []
        for result in results:
            selector = result["selectors"][name]
            values.append(selector["mean_total_benefit"] if name == "random" else selector["total_benefit"])
        axes[0].bar(x + offset, values, width, label=name.capitalize(), color=color)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Total reconstruction-fit gain")
    axes[0].set_title("(a) Matched-budget selector gain", fontweight="bold")
    axes[0].legend(frameon=False, ncol=2)
    axes[0].grid(axis="y", alpha=0.15)

    percentiles = [result["selectors"]["random"]["se_percentile"] for result in results]
    oracle_eff = [result["comparisons"]["se_oracle_efficiency_pct"] for result in results]
    axes[1].plot(x, percentiles, "o-", color="#3F7EAB", label="SE percentile vs random")
    axes[1].plot(x, oracle_eff, "s--", color="#2A9D8F", label="SE / oracle gain")
    axes[1].axhline(95, color="#777777", linestyle=":", linewidth=1)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Percent (%)")
    axes[1].set_title("(b) Selector efficiency", fontweight="bold")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.15)

    FIGURE_STUDIO_OUT.mkdir(parents=True, exist_ok=True)
    output = FIGURE_STUDIO_OUT / "fig_safety_valve_selector_control.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    (PAPER_FIGURES / output.name).write_bytes(output.read_bytes())
    return output


def main() -> None:
    stress, source = load_inputs()
    results = [analyze_condition(condition, stress, source) for condition in STRESS_CONDITIONS]
    json_path, csv_path = write_outputs(results)
    figure_path = make_figure(results)
    for result in results:
        se = result["selectors"]["se"]
        random = result["selectors"]["random"]
        density = result["selectors"]["density"]
        oracle = result["selectors"]["oracle"]
        print(
            f"{result['condition']}: budget={result['budget']}, "
            f"SE={se['total_benefit']:.2f}, random={random['mean_total_benefit']:.2f} "
            f"(pct={random['se_percentile']:.1f}, p={random['one_sided_p']:.4f}), "
            f"density={density['total_benefit']:.2f}, oracle={oracle['total_benefit']:.2f}"
        )
    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")
    print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()
