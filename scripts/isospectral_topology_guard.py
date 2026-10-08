"""Isospectral audit of information contributed by the SE safety valve."""
from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from loopse.struct_entropy import StructEntropyConfig, StructEntropyEngine  # noqa: E402
from spectral_adaptive_rank_experiment import (  # noqa: E402
    effective_rank_from_spectrum,
    randomized_low_rank_background,
)

RESULT_DIR = PROJECT_ROOT / "data" / "results" / "tensor_math"
FIGURE_DIR = PROJECT_ROOT / "figure_studio" / "output"
PAPER_FIGURES = (
    PROJECT_ROOT / "docs" / "DCDS-S 论文撰写" / "论文撰写v3"
    / "v3.7_AIMS" / "figures"
)

N = 500
N_MODULES = 15
LEADING_VALUES = np.arange(100.0, 85.0, -1.0)
COMMON_TAIL = 10.0
WEAK_TAIL = 0.1
STRESSED_TAIL = 4.0
L = 30
EPSILON = 0.10
R_MIN = 3
R_MAX = 30
R_LARGE = 20
TAU = 4.5
REPLICATES = 50
MASTER_SEED = 20_260_813
PROBE_SEED = 42


def _orthonormal_constant_basis(size: int) -> np.ndarray:
    constant = np.ones(size, dtype=float) / np.sqrt(size)
    projector = np.eye(size) - np.outer(constant, constant)
    basis = [constant]
    for column in projector.T:
        residual = column.copy()
        for vector in basis:
            residual -= vector * np.dot(vector, residual)
        norm = np.linalg.norm(residual)
        if norm > 1e-10:
            basis.append(residual / norm)
    result = np.column_stack(basis)
    if result.shape != (size, size):
        raise AssertionError("failed to construct a complete orthonormal basis")
    return result


def construct_matrix(hidden_tail: float) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.full(N_MODULES, N // N_MODULES, dtype=int)
    sizes[: N % N_MODULES] += 1
    matrix = np.zeros((N, N), dtype=float)
    labels = np.empty(N, dtype=int)
    start = 0
    for module, (size, leading) in enumerate(zip(sizes, LEADING_VALUES)):
        basis = _orthonormal_constant_basis(int(size))
        eigenvalues = np.r_[leading, COMMON_TAIL, np.full(size - 2, hidden_tail)]
        block = (basis * eigenvalues) @ basis.T
        block[np.abs(block) < 1e-12] = 0.0
        if block.min() < -1e-10:
            raise AssertionError("construction is not entrywise nonnegative")
        stop = start + int(size)
        matrix[start:stop, start:stop] = np.maximum(block, 0.0)
        labels[start:stop] = module
        start = stop
    return matrix, labels


def permute_topology(
    matrix: np.ndarray, labels: np.ndarray, topology: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if topology == "contiguous":
        order = rng.permutation(N_MODULES)
        permutation = np.concatenate([np.flatnonzero(labels == module) for module in order])
    elif topology == "diffuse":
        permutation = rng.permutation(len(matrix))
    else:
        raise ValueError(f"unknown topology: {topology}")
    return (
        matrix[np.ix_(permutation, permutation)],
        labels[permutation],
        permutation,
    )


def exact_spectrum(matrix: np.ndarray) -> np.ndarray:
    values = np.linalg.eigvalsh(matrix)
    return np.sort(np.abs(values))[::-1]


def exact_rank_background(matrix: np.ndarray, rank: int) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(np.abs(values))[::-1]
    values = values[order]
    vectors = vectors[:, order]
    background = (vectors[:, :rank] * values[:rank]) @ vectors[:, :rank].T
    background[np.abs(background) < 1e-10] = 0.0
    return np.maximum((background + background.T) / 2.0, 0.0)


def local_contact_mass(matrix: np.ndarray, max_distance: int = 34) -> float:
    rows, columns = np.indices(matrix.shape)
    mask = np.abs(rows - columns) < max_distance
    total = float(matrix.sum())
    return float(matrix[mask].sum() / total) if total > 0 else 0.0


def _compute_entropy(matrix: np.ndarray) -> float:
    engine = StructEntropyEngine(StructEntropyConfig(max_levels=3, min_tad_size=5))
    return float(engine.run(matrix, resolution=10_000)["entropy_2d"])


def summarize_matrix(matrix: np.ndarray, labels: np.ndarray) -> dict:
    probe, _, _, observed_spectrum = randomized_low_rank_background(
        matrix, rank=5, oversamples=25, n_iter=2, seed=PROBE_SEED
    )
    exact_probe = exact_rank_background(matrix, 5)
    r_spectral = effective_rank_from_spectrum(
        observed_spectrum[:L], EPSILON, R_MIN, R_MAX
    )
    probe_entropy = _compute_entropy(probe)
    exact_probe_entropy = _compute_entropy(exact_probe)
    triggered = bool(probe_entropy > TAU and r_spectral < R_LARGE)
    r_valve = R_LARGE if triggered else r_spectral
    spectral_background, fit_spectral, _, _ = randomized_low_rank_background(
        matrix, r_spectral, oversamples=10, n_iter=2, seed=PROBE_SEED
    )
    valve_background, fit_valve, _, _ = randomized_low_rank_background(
        matrix, r_valve, oversamples=10, n_iter=2, seed=PROBE_SEED
    )
    spectrum = exact_spectrum(matrix)
    energy = spectrum ** 2
    total_energy = float(energy.sum())
    full_energy_at_spectral = float(energy[:r_spectral].sum() / total_energy)
    full_energy_at_valve = float(energy[:r_valve].sum() / total_energy)
    return {
        "r_spectral": int(r_spectral),
        "r_valve": int(r_valve),
        "probe_entropy": probe_entropy,
        "exact_rank5_entropy": exact_probe_entropy,
        "probe_relative_error_to_exact_rank5": float(
            np.linalg.norm(probe - exact_probe, "fro")
            / (np.linalg.norm(exact_probe, "fro") + 1e-15)
        ),
        "triggered": triggered,
        "full_energy_at_spectral": full_energy_at_spectral,
        "full_energy_at_valve": full_energy_at_valve,
        "fit_spectral": float(fit_spectral),
        "fit_valve": float(fit_valve),
        "fit_gain": float(fit_valve - fit_spectral),
        "density_pct": float(100.0 * np.count_nonzero(matrix) / matrix.size),
        "total_contact": float(matrix.sum()),
        "degree_min": float(matrix.sum(axis=1).min()),
        "degree_max": float(matrix.sum(axis=1).max()),
        "local_contact_mass": local_contact_mass(matrix),
        "observed_singular_values": observed_spectrum[:L].tolist(),
        "exact_singular_values": spectrum.tolist(),
    }


def evaluate() -> dict:
    logging.getLogger("loopse").setLevel(logging.WARNING)
    rng = np.random.default_rng(MASTER_SEED)
    records = []
    base_by_tail = {}
    for tail_name, tail_value in [("weak", WEAK_TAIL), ("stressed", STRESSED_TAIL)]:
        base, labels = construct_matrix(tail_value)
        base_by_tail[tail_name] = (base, labels)
        for topology in ["contiguous", "diffuse"]:
            for replicate in range(REPLICATES):
                matrix, permuted_labels, permutation = permute_topology(
                    base, labels, topology, rng
                )
                result = summarize_matrix(matrix, permuted_labels)
                result.update({
                    "tail": tail_name,
                    "hidden_tail": tail_value,
                    "topology": topology,
                    "replicate": replicate,
                    "permutation_checksum": int(np.dot(
                        np.arange(len(permutation), dtype=np.int64), permutation
                    )),
                })
                records.append(result)

    summaries = []
    for tail_name in ["weak", "stressed"]:
        for topology in ["contiguous", "diffuse"]:
            rows = [
                row for row in records
                if row["tail"] == tail_name and row["topology"] == topology
            ]
            summaries.append({
                "tail": tail_name,
                "topology": topology,
                "n": len(rows),
                "mean_probe_entropy": float(np.mean([row["probe_entropy"] for row in rows])),
                "mean_exact_rank5_entropy": float(np.mean([
                    row["exact_rank5_entropy"] for row in rows
                ])),
                "max_probe_exact_rank5_relative_error": float(np.max([
                    row["probe_relative_error_to_exact_rank5"] for row in rows
                ])),
                "probe_exact_trigger_agreement_pct": float(100 * np.mean([
                    (row["probe_entropy"] > TAU) == (row["exact_rank5_entropy"] > TAU)
                    for row in rows
                ])),
                "min_probe_entropy": float(np.min([row["probe_entropy"] for row in rows])),
                "max_probe_entropy": float(np.max([row["probe_entropy"] for row in rows])),
                "trigger_rate_pct": float(100 * np.mean([row["triggered"] for row in rows])),
                "r_spectral_values": sorted({row["r_spectral"] for row in rows}),
                "mean_full_energy_spectral_pct": float(100 * np.mean([
                    row["full_energy_at_spectral"] for row in rows
                ])),
                "mean_full_energy_valve_pct": float(100 * np.mean([
                    row["full_energy_at_valve"] for row in rows
                ])),
                "spectral_target_rate_pct": float(100 * np.mean([
                    row["full_energy_at_spectral"] >= 1 - EPSILON for row in rows
                ])),
                "valve_target_rate_pct": float(100 * np.mean([
                    row["full_energy_at_valve"] >= 1 - EPSILON for row in rows
                ])),
                "mean_fit_spectral": float(np.mean([row["fit_spectral"] for row in rows])),
                "mean_fit_valve": float(np.mean([row["fit_valve"] for row in rows])),
                "mean_fit_gain": float(np.mean([row["fit_gain"] for row in rows])),
                "mean_local_contact_mass_pct": float(100 * np.mean([
                    row["local_contact_mass"] for row in rows
                ])),
            })

    weak, _ = base_by_tail["weak"]
    stressed, _ = base_by_tail["stressed"]
    weak_spectrum = exact_spectrum(weak)
    stressed_spectrum = exact_spectrum(stressed)
    invariants = {
        "max_first30_exact_spectrum_difference": float(
            np.max(np.abs(weak_spectrum[:L] - stressed_spectrum[:L]))
        ),
        "density_difference_pct": float(abs(
            100 * np.count_nonzero(weak) / weak.size
            - 100 * np.count_nonzero(stressed) / stressed.size
        )),
        "total_contact_difference": float(abs(weak.sum() - stressed.sum())),
        "max_sorted_degree_difference": float(np.max(np.abs(
            np.sort(weak.sum(axis=1)) - np.sort(stressed.sum(axis=1))
        ))),
    }
    summary_map = {(row["tail"], row["topology"]): row for row in summaries}
    safe = summary_map[("weak", "contiguous")]
    risk = summary_map[("stressed", "diffuse")]
    criteria = {
        "observed_spectrum_identical": (
            invariants["max_first30_exact_spectrum_difference"] < 1e-8
            and safe["r_spectral_values"] == risk["r_spectral_values"]
        ),
        "se_separates_paired_conditions": (
            safe["max_probe_entropy"] <= TAU
            and risk["trigger_rate_pct"] >= 95.0
        ),
        "spectral_target_safe_but_not_risk": (
            safe["spectral_target_rate_pct"] >= 95.0
            and risk["spectral_target_rate_pct"] <= 5.0
        ),
        "valve_restores_risk_target": risk["valve_target_rate_pct"] >= 95.0,
        "coordinate_locality_differs": (
            safe["mean_local_contact_mass_pct"]
            > risk["mean_local_contact_mass_pct"] + 10.0
        ),
        "randomized_exact_trigger_agreement": all(
            row["probe_exact_trigger_agreement_pct"] == 100.0 for row in summaries
        ),
        "discordant_cells_reported": all(
            key in summary_map for key in [
                ("weak", "diffuse"), ("stressed", "contiguous")
            ]
        ),
    }
    return {
        "design": {
            "n": N,
            "n_modules": N_MODULES,
            "leading_values": LEADING_VALUES.tolist(),
            "common_tail": COMMON_TAIL,
            "weak_tail": WEAK_TAIL,
            "stressed_tail": STRESSED_TAIL,
            "observable_spectrum_length": L,
            "epsilon": EPSILON,
            "tau": TAU,
            "r_large": R_LARGE,
            "replicates_per_cell": REPLICATES,
            "master_seed": MASTER_SEED,
            "probe_seed": PROBE_SEED,
        },
        "invariants": invariants,
        "summaries": summaries,
        "decision_criteria": criteria,
        "bounded_claim_supported": all(criteria.values()),
        "records": records,
    }


def write_outputs(payload: dict) -> tuple[Path, Path]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULT_DIR / "isospectral_topology_guard.json"
    csv_path = RESULT_DIR / "isospectral_topology_guard_summary.csv"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload["summaries"][0]))
        writer.writeheader()
        writer.writerows(payload["summaries"])
    return json_path, csv_path


def make_figure(payload: dict) -> Path:
    summaries = {
        (row["tail"], row["topology"]): row for row in payload["summaries"]
    }
    order = [
        ("weak", "contiguous"),
        ("weak", "diffuse"),
        ("stressed", "contiguous"),
        ("stressed", "diffuse"),
    ]
    labels = ["Weak / contiguous", "Weak / diffuse", "Stressed / contiguous", "Stressed / diffuse"]
    # Okabe-Ito-derived colors: topology is encoded redundantly by light/dark
    # pairs and by the explicit x-axis labels, so no separate legend is needed.
    colors = ["#B8BEC6", "#56B4E9", "#E69F00", "#D55E00"]
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.15), constrained_layout=True)

    safe_record = next(
        row for row in payload["records"]
        if row["tail"] == "weak" and row["topology"] == "contiguous"
    )
    risk_record = next(
        row for row in payload["records"]
        if row["tail"] == "stressed" and row["topology"] == "diffuse"
    )
    x = np.arange(1, L + 1)
    axes[0].plot(x, safe_record["exact_singular_values"][:L], color="#0072B2", lw=2.2)
    axes[0].text(
        0.04, 0.08,
        "Weak / contiguous = stressed / diffuse\n(exactly coincident first 30 values)",
        transform=axes[0].transAxes, fontsize=8.2, color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#C9CDD2", lw=0.6),
    )
    axes[0].set_xlabel("Observed singular-value index")
    axes[0].set_ylabel("Singular value")
    axes[0].set_title("(a) Identical observed spectra", fontweight="bold")
    axes[0].grid(alpha=0.18)

    entropy = [summaries[key]["mean_probe_entropy"] for key in order]
    trigger = [summaries[key]["trigger_rate_pct"] for key in order]
    positions = np.arange(len(order))
    bars = axes[1].bar(positions, entropy, color=colors, width=0.65)
    axes[1].axhline(TAU, color="#333333", linestyle="--", lw=1.2)
    axes[1].text(3.47, TAU + 0.035, r"$\tau=4.5$", ha="right", va="bottom",
                 fontsize=8.2, color="#333333")
    axes[1].set_xticks(positions, labels, rotation=20, ha="right")
    axes[1].set_ylabel("Trial-background structural entropy")
    axes[1].set_title("(b) Topology-sensitive intervention", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.18)
    for bar, rate in zip(bars, trigger):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.035,
            f"{rate:.0f}% trigger",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[1].set_ylim(0, max(entropy) + 0.55)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURE_DIR / "fig_isospectral_topology_guard.png"
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    (PAPER_FIGURES / output.name).write_bytes(output.read_bytes())
    return output


def main() -> None:
    payload = evaluate()
    json_path, csv_path = write_outputs(payload)
    figure_path = make_figure(payload)
    for row in payload["summaries"]:
        print(
            f"{row['tail']:>8s} / {row['topology']:<10s}: "
            f"SE={row['mean_probe_entropy']:.3f}, "
            f"trigger={row['trigger_rate_pct']:.0f}%, "
            f"energy spectral/valve={row['mean_full_energy_spectral_pct']:.1f}%/"
            f"{row['mean_full_energy_valve_pct']:.1f}%, "
            f"fit gain={row['mean_fit_gain']:.2f}"
        )
    print(f"criteria={payload['decision_criteria']}")
    print(f"bounded_claim_supported={payload['bounded_claim_supported']}")
    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")
    print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()
