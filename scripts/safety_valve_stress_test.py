"""Prespecified stress test for the structural-entropy safety valve."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cooler
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from loopse.tensor_engine import TensorEngine  # noqa: E402

RESULT_DIR = PROJECT_ROOT / "data" / "results" / "tensor_math"
FIGURE_STUDIO_OUT = PROJECT_ROOT / "figure_studio" / "output"
PAPER_FIGURES = (
    PROJECT_ROOT / "docs" / "DCDS-S 论文撰写" / "论文撰写v3"
    / "v3.7_AIMS" / "figures"
)

TAU = 4.5
R_LARGE = 20
R_MIN = 3
R_MAX = 30
R_FIXED = 25
OVERSAMPLES = 10
N_ITER = 2
SEED = 42
RESOLUTION = 10_000

CONDITIONS = [
    {"id": "default", "label": r"$\epsilon=0.10, L=30$", "epsilon": 0.10, "spectrum_budget": 30},
    {"id": "eps015", "label": r"$\epsilon=0.15, L=30$", "epsilon": 0.15, "spectrum_budget": 30},
    {"id": "L20", "label": r"$\epsilon=0.10, L=20$", "epsilon": 0.10, "spectrum_budget": 20},
    {"id": "L15", "label": r"$\epsilon=0.10, L=15$", "epsilon": 0.10, "spectrum_budget": 15},
    {"id": "L10", "label": r"$\epsilon=0.10, L=10$", "epsilon": 0.10, "spectrum_budget": 10},
]

CELL_LINES = {
    "GM12878": {
        "uri": f"{PROJECT_ROOT / 'data' / 'raw' / '4DNFIXP4QG5B.mcool'}::/resolutions/{RESOLUTION}",
        "chrom_prefix": "chr",
    },
    "K562": {
        "uri": f"{PROJECT_ROOT / 'data' / 'raw' / 'K562_4DNFI4QQPDMR_MboI_GRCh38.mcool'}::/resolutions/{RESOLUTION}",
        "chrom_prefix": "chr",
    },
    "IMR90": {
        "uri": str(PROJECT_ROOT / "data" / "raw" / "IMR90_combined.cool"),
        "chrom_prefix": "",
    },
}


def effective_rank_from_prefix(
    singular_values, epsilon: float, spectrum_budget: int,
    r_min: int = R_MIN, r_max: int = R_MAX,
) -> int:
    values = np.asarray(singular_values, dtype=np.float64)[:spectrum_budget]
    values = values[values > 0]
    if len(values) == 0:
        return r_min
    energy = values**2
    total = float(energy.sum())
    if total < 1e-15:
        return r_min
    index = int(np.searchsorted(np.cumsum(energy) / total, 1.0 - epsilon, side="left"))
    return min(max(index + 1, r_min), r_max)


def aggregate_condition(records: list[dict]) -> dict:
    if not records:
        raise ValueError("condition has no records")
    triggered = [record for record in records if record["triggered"]]
    nontriggered = [record for record in records if not record["triggered"]]

    def recovery(group):
        recoverable = sum(max(record["fit_fixed25"] - record["fit_spectral"], 0.0) for record in group)
        recovered = sum(
            min(
                max(record["fit_valve"] - record["fit_spectral"], 0.0),
                max(record["fit_fixed25"] - record["fit_spectral"], 0.0),
            )
            for record in group
        )
        return 100.0 * recovered / recoverable if recoverable > 0 else 0.0

    added_rank = sum(record["r_valve"] - record["r_spectral"] for record in records)
    total_fit_gain = sum(record["fit_valve"] - record["fit_spectral"] for record in records)
    trigger_gains = [record["fit_valve"] - record["fit_spectral"] for record in triggered]
    nontrigger_changes = [abs(record["fit_valve"] - record["fit_spectral"]) for record in nontriggered]
    mean_fixed = float(np.mean([record["fit_fixed25"] for record in records]))
    mean_spectral = float(np.mean([record["fit_spectral"] for record in records]))
    mean_valve = float(np.mean([record["fit_valve"] for record in records]))

    return {
        "n_windows": len(records),
        "n_trigger": len(triggered),
        "trigger_rate_pct": 100.0 * len(triggered) / len(records),
        "spectral_total_rank": sum(record["r_spectral"] for record in records),
        "valve_total_rank": sum(record["r_valve"] for record in records),
        "added_rank_budget": added_rank,
        "mean_fit_fixed25": mean_fixed,
        "mean_fit_spectral": mean_spectral,
        "mean_fit_valve": mean_valve,
        "mean_fit_gain_all": mean_valve - mean_spectral,
        "mean_fit_gain_triggered": (
            float(np.mean(trigger_gains))
            if triggered else 0.0
        ),
        "n_trigger_fit_improved": sum(gain > 0 for gain in trigger_gains),
        "min_trigger_fit_gain": min(trigger_gains, default=0.0),
        "median_trigger_fit_gain": float(np.median(trigger_gains)) if trigger_gains else 0.0,
        "max_trigger_fit_gain": max(trigger_gains, default=0.0),
        "recovery_fraction_all_pct": recovery(records),
        "recovery_fraction_triggered_pct": recovery(triggered),
        "n_nontrigger_changed": sum(change > 1e-12 for change in nontrigger_changes),
        "max_nontrigger_fit_change": max(nontrigger_changes, default=0.0),
        "fit_gain_per_added_rank": total_fit_gain / added_rank if added_rank else 0.0,
    }


def clean_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix = (matrix + matrix.T) / 2.0
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(matrix, 0.0)


def randomized_fit(matrix: np.ndarray, rank: int) -> float:
    n = matrix.shape[1]
    sketch_rank = min(rank + OVERSAMPLES, min(matrix.shape))
    rng = np.random.RandomState(SEED)
    omega = rng.normal(size=(n, sketch_rank))
    y = matrix @ omega
    for _ in range(N_ITER):
        y, _ = np.linalg.qr(y, mode="reduced")
        y = matrix @ (matrix.T @ y)
    q, _ = np.linalg.qr(y, mode="reduced")
    b = q.T @ matrix
    u_hat, singular_values, vt = np.linalg.svd(b, full_matrices=False)
    background = (q @ u_hat[:, :rank] * singular_values[:rank]) @ vt[:rank, :]
    background = np.maximum((background + background.T) / 2.0, 0.0)
    return TensorEngine._compute_fit_score_from_matrices(matrix, background)


def load_sources() -> dict[str, dict]:
    sources = {}
    for cell_line in CELL_LINES:
        path = RESULT_DIR / f"se_safety_valve_{cell_line}.json"
        sources[cell_line] = json.loads(path.read_text(encoding="utf-8"))
    return sources


def load_cache(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def required_ranks(record: dict) -> set[int]:
    ranks = {R_FIXED}
    for condition in CONDITIONS:
        rank = effective_rank_from_prefix(
            record["probe_singular_values"], condition["epsilon"], condition["spectrum_budget"]
        )
        ranks.add(rank)
        ranks.add(max(rank, R_LARGE) if record["probe_entropy"] > TAU else rank)
    return ranks


def existing_fit(record: dict, rank: int):
    value = record.get(f"fit_rank{rank}")
    return None if value is None else float(value)


def evaluate_all() -> tuple[list[dict], dict]:
    sources = load_sources()
    cache_path = RESULT_DIR / "safety_valve_stress_fit_cache.json"
    cache = load_cache(cache_path)
    all_rows = []

    for cell_line, config in CELL_LINES.items():
        cooler_obj = cooler.Cooler(config["uri"])
        records = sources[cell_line]["all_regions"]
        for index, record in enumerate(records, 1):
            cache_key = f"{cell_line}|{record['label']}"
            fit_by_rank = {str(rank): existing_fit(record, rank) for rank in required_ranks(record)}
            fit_by_rank.update(cache.get(cache_key, {}))
            missing = [rank for rank in required_ranks(record) if fit_by_rank.get(str(rank)) is None]
            if missing:
                chrom = f"{config['chrom_prefix']}{record['chrom']}"
                start = int(record["start_bp"])
                region = f"{chrom}:{start}-{start + 500 * RESOLUTION}"
                matrix = clean_matrix(cooler_obj.matrix(balance=False).fetch(region))
                for rank in sorted(missing):
                    fit_by_rank[str(rank)] = randomized_fit(matrix, rank)
                cache[cache_key] = fit_by_rank
                save_json(cache_path, cache)
            print(f"[{cell_line} {index:02d}/36] {record['label']}: ranks={sorted(required_ranks(record))}", flush=True)

            for condition in CONDITIONS:
                r_spectral = effective_rank_from_prefix(
                    record["probe_singular_values"], condition["epsilon"], condition["spectrum_budget"]
                )
                triggered = record["probe_entropy"] > TAU and r_spectral < R_LARGE
                r_valve = R_LARGE if triggered else r_spectral
                all_rows.append({
                    "condition": condition["id"],
                    "cell_line": cell_line,
                    "label": record["label"],
                    "se": float(record["probe_entropy"]),
                    "epsilon": condition["epsilon"],
                    "spectrum_budget": condition["spectrum_budget"],
                    "triggered": triggered,
                    "r_spectral": r_spectral,
                    "r_valve": r_valve,
                    "fit_spectral": float(fit_by_rank[str(r_spectral)]),
                    "fit_valve": float(fit_by_rank[str(r_valve)]),
                    "fit_fixed25": float(fit_by_rank[str(R_FIXED)]),
                })
    return all_rows, cache


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for condition in CONDITIONS:
        condition_rows = [row for row in rows if row["condition"] == condition["id"]]
        overall = aggregate_condition(condition_rows)
        summary.append({"condition": condition["id"], "scope": "All", **condition, **overall})
        for cell_line in CELL_LINES:
            group = [row for row in condition_rows if row["cell_line"] == cell_line]
            summary.append({"condition": condition["id"], "scope": cell_line, **condition, **aggregate_condition(group)})
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def make_figure(summary: list[dict]) -> Path:
    overall = [row for row in summary if row["scope"] == "All"]
    labels = [row["label"] for row in overall]
    x = np.arange(len(overall))
    colors = ["#B8BEC6", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)

    trigger = np.array([row["trigger_rate_pct"] for row in overall])
    budgets = np.array([row["added_rank_budget"] for row in overall])
    bars = axes[0].bar(x, trigger, 0.62, color=colors,
                       edgecolor="#333333", linewidth=0.55)
    axes[0].set_ylabel("Trigger rate (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_xticks(x, labels, rotation=18, ha="right")
    axes[0].set_title("(a) Windows receiving valve protection", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.15)
    for bar, rate, budget in zip(bars, trigger, budgets):
        y = max(rate + 2.0, 3.0)
        axes[0].text(bar.get_x() + bar.get_width() / 2, y,
                     f"{rate:.1f}%\n+$r$ {int(budget)}", ha="center", va="bottom",
                     fontsize=8, color="#333333")

    # A horizontal dot-and-stem display is easier to compare than the previous
    # budget-recovery scatter, which used only four nonzero points.
    stress = overall[1:]
    y = np.arange(len(stress))
    recovery = np.array([row["recovery_fraction_triggered_pct"] for row in stress])
    stress_colors = colors[1:]
    for yi, value, color in zip(y, recovery, stress_colors):
        axes[1].hlines(yi, 0, value, color=color, lw=3.0, alpha=0.75)
        axes[1].scatter(value, yi, s=78, color=color, edgecolor="#333333",
                        linewidth=0.55, zorder=3)
        axes[1].text(value + 2.0, yi, f"{value:.1f}%", va="center", fontsize=8.5)
    axes[1].set_yticks(y, [row["label"] for row in stress])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 86)
    axes[1].set_xlabel("Recovered fit gap on triggered windows (%)")
    axes[1].set_title("(b) Fidelity recovered as spectral information decreases",
                      fontweight="bold")
    axes[1].grid(axis="x", alpha=0.15)
    axes[1].spines["left"].set_visible(False)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    FIGURE_STUDIO_OUT.mkdir(parents=True, exist_ok=True)
    output = FIGURE_STUDIO_OUT / "fig_safety_valve_stress_test.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    (PAPER_FIGURES / output.name).write_bytes(output.read_bytes())
    return output


def main() -> None:
    rows, _ = evaluate_all()
    summary = summarize(rows)
    payload = {
        "preregistered_conditions": CONDITIONS,
        "parameters": {
            "tau": TAU, "r_large": R_LARGE, "r_min": R_MIN,
            "r_max": R_MAX, "r_fixed": R_FIXED, "oversamples": OVERSAMPLES,
            "power_iterations": N_ITER, "seed": SEED,
        },
        "summary": summary,
        "window_results": rows,
    }
    json_path = RESULT_DIR / "safety_valve_stress_test.json"
    csv_path = RESULT_DIR / "safety_valve_stress_test_summary.csv"
    save_json(json_path, payload)
    write_csv(csv_path, summary)
    figure_path = make_figure(summary)
    print("\nOverall results:")
    for row in summary:
        if row["scope"] == "All":
            print(
                f"  {row['condition']}: trigger={row['n_trigger']}/108, "
                f"added_rank={row['added_rank_budget']}, "
                f"fit_gain={row['mean_fit_gain_all']:.3f}, "
                f"triggered_recovery={row['recovery_fraction_triggered_pct']:.1f}%"
            )
    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")
    print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()
