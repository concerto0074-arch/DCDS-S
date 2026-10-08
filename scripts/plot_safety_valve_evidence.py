"""Build the Section 5.4 safety-valve evidence figure from saved results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = PROJECT_ROOT / "data" / "results" / "tensor_math"
PAPER_FIGURE_DIR = (
    PROJECT_ROOT
    / "docs"
    / "DCDS-S 论文撰写"
    / "论文撰写v3"
    / "v3.7_AIMS"
    / "figures"
)

GUARD_JSON = RESULT_DIR / "isospectral_topology_guard.json"
STRESS_JSON = RESULT_DIR / "safety_valve_stress_test.json"
OUTPUT_STEM = "fig_safety_valve_evidence"

SPECTRAL_COLOR = "#0072B2"
VALVE_COLOR = "#D55E00"
NEUTRAL = "#7A7A7A"
GRID = "#D8D8D8"

CONTROL_ORDER = [
    ("weak", "contiguous"),
    ("weak", "diffuse"),
    ("stressed", "contiguous"),
    ("stressed", "diffuse"),
]
CONTROL_LABELS = [
    "0.1, contiguous",
    "0.1, permuted",
    "4.0, contiguous",
    "4.0, permuted",
]
STRESS_ORDER = ["default", "eps015", "L20", "L15", "L10"]
STRESS_LABELS = [
    r"$\epsilon=0.10,\ L=30$",
    r"$\epsilon=0.15,\ L=30$",
    r"$\epsilon=0.10,\ L=20$",
    r"$\epsilon=0.10,\ L=15$",
    r"$\epsilon=0.10,\ L=10$",
]


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_control_rows() -> list[dict]:
    payload = _read_json(GUARD_JSON)
    by_key = {(row["tail"], row["topology"]): row for row in payload["summaries"]}
    rows = [by_key[key] for key in CONTROL_ORDER]

    if len(rows) != 4:
        raise ValueError("expected four matched-prefix control conditions")
    if any(row["r_spectral_values"] != [14] for row in rows):
        raise ValueError("the controlled conditions no longer share r_eff=14")
    if payload["invariants"]["max_first30_exact_spectrum_difference"] > 1e-10:
        raise ValueError("the first 30 exact singular values are not matched")
    return rows


def _load_stress_rows() -> list[dict]:
    payload = _read_json(STRESS_JSON)
    aggregate = {
        row["id"]: row for row in payload["summary"] if row["scope"] == "All"
    }
    rows = [aggregate[key] for key in STRESS_ORDER]
    if len(rows) != 5 or any(row["n_windows"] != 108 for row in rows):
        raise ValueError("expected five aggregate conditions over 108 windows")
    return rows


def _style_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(length=3, width=0.7)
    axis.set_axisbelow(True)


def _zebra_bands(axis: plt.Axes, rows: int) -> None:
    """Draw faint alternating horizontal bands to guide the eye across rows."""
    for row in range(rows):
        if row % 2 == 0:
            axis.axhspan(row - 0.5, row + 0.5, color="#F2F2F2", zorder=0)


def _draw_dumbbells(
    axis: plt.Axes,
    left: np.ndarray,
    right: np.ndarray,
    y: np.ndarray,
    triggered: np.ndarray,
) -> None:
    """Draw spectral (blue) vs valve (orange) markers.

    ``triggered`` is a boolean mask taken from the real trigger decision. The
    dumbbell connector and the orange valve marker are drawn only for
    triggered rows; dormant rows show a single blue circle so the orange
    marker never misleads the reader into thinking the valve acted.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    triggered = np.asarray(triggered, dtype=bool)

    # A light connector joins the spectral baseline to the valve result only on
    # rows where the valve acted; dormant rows show a single blue marker.
    for yi, x0, x1, is_on in zip(y, left, right, triggered):
        if is_on:
            axis.plot(
                [x0, x1],
                [yi, yi],
                color=NEUTRAL,
                linewidth=1.4,
                alpha=0.55,
                solid_capstyle="round",
                zorder=2,
            )

    axis.scatter(
        left,
        y,
        s=68,
        marker="o",
        color=SPECTRAL_COLOR,
        edgecolor="white",
        linewidth=1.1,
        zorder=3,
    )
    if triggered.any():
        axis.scatter(
            right[triggered],
            y[triggered],
            s=64,
            marker="D",
            color=VALVE_COLOR,
            edgecolor="white",
            linewidth=1.1,
            zorder=4,
        )


def build_figure(control_rows: list[dict], stress_rows: list[dict]) -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10.2,
            "axes.labelsize": 10.4,
            "axes.titlesize": 11.4,
            "legend.fontsize": 9.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # The source width is kept close to the journal text width so that labels
    # remain readable after LaTeX placement instead of being heavily downscaled.
    figure = plt.figure(figsize=(7.4, 3.45), constrained_layout=True)
    grid = figure.add_gridspec(1, 3, width_ratios=(1.05, 1.28, 1.72), wspace=0.26)
    ax_a = figure.add_subplot(grid[0, 0])
    ax_b = figure.add_subplot(grid[0, 1])
    ax_c = figure.add_subplot(grid[0, 2])

    # (a) Factorial control: SE supplies coordinate information absent from the
    # shared 30-value spectral prefix.
    control_by_key = {
        (row["tail"], row["topology"]): row for row in control_rows
    }
    entropy = np.array(
        [
            [
                control_by_key[("weak", "contiguous")]["mean_probe_entropy"],
                control_by_key[("stressed", "contiguous")]["mean_probe_entropy"],
            ],
            [
                control_by_key[("weak", "diffuse")]["mean_probe_entropy"],
                control_by_key[("stressed", "diffuse")]["mean_probe_entropy"],
            ],
        ]
    )
    ax_a.imshow(entropy, cmap="cividis", vmin=4.0, vmax=5.0, aspect="auto")
    ax_a.set_xticks([0, 1], ["0.1", "4"])
    ax_a.set_yticks([0, 1], ["Contiguous", "Permuted"])
    ax_a.set_xlabel("Omitted singular values")
    ax_a.set_title("(a) Matched spectral prefix", loc="left", fontweight="bold", pad=10)
    for row_index, topology in enumerate(("contiguous", "diffuse")):
        for col_index, tail in enumerate(("weak", "stressed")):
            row = control_by_key[(tail, topology)]
            triggered = row["trigger_rate_pct"] > 50.0
            text_color = "white" if topology == "contiguous" else "#202020"
            ax_a.scatter(
                [col_index],
                [row_index - 0.17],
                s=52,
                marker="o",
                facecolor="#202020" if triggered else "white",
                edgecolor="#202020",
                linewidth=1.0,
                zorder=4,
            )
            ax_a.text(
                col_index,
                row_index,
                f"{row['mean_probe_entropy']:.2f}",
                ha="center",
                va="center",
                fontsize=9.0,
                color=text_color,
            )
    ax_a.tick_params(length=0)
    for spine in ax_a.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("white")

    # (b) Controlled reconstruction consequence.
    y_control = np.arange(4)[::-1]
    spectral_energy = np.array(
        [row["mean_full_energy_spectral_pct"] for row in control_rows]
    )
    valve_energy = np.array(
        [row["mean_full_energy_valve_pct"] for row in control_rows]
    )
    control_triggered = np.array(
        [row["trigger_rate_pct"] > 50.0 for row in control_rows]
    )
    _zebra_bands(ax_b, len(y_control))
    _draw_dumbbells(ax_b, spectral_energy, valve_energy, y_control, control_triggered)
    ax_b.axvline(90.0, color="#555555", linestyle=(0, (2, 2)), linewidth=1.0)
    ax_b.text(
        90.15,
        3.5,
        "90% target",
        fontsize=7.7,
        color="#555555",
        ha="left",
        va="top",
    )
    ax_b.set_yticks(y_control, CONTROL_LABELS)
    ax_b.set_xlim(86.0, 100.4)
    ax_b.set_xticks([90, 95, 100])
    ax_b.set_ylim(-0.55, 3.55)
    ax_b.set_xlabel("Full-spectrum energy retained (%)")
    ax_b.set_title("(b) Controlled intervention", loc="left", fontweight="bold", pad=10)
    ax_b.grid(axis="x", color=GRID, linewidth=0.55)
    _style_axis(ax_b)

    # (c) Aggregate behavior on 108 real windows.
    y_stress = np.arange(5)[::-1]
    spectral_retention = np.array(
        [100.0 * row["mean_fit_spectral"] / row["mean_fit_fixed25"] for row in stress_rows]
    )
    valve_retention = np.array(
        [100.0 * row["mean_fit_valve"] / row["mean_fit_fixed25"] for row in stress_rows]
    )
    stress_triggered = np.array([row["n_trigger"] > 0 for row in stress_rows])
    _zebra_bands(ax_c, len(y_stress))
    _draw_dumbbells(
        ax_c, spectral_retention, valve_retention, y_stress, stress_triggered
    )
    ax_c.set_yticks(y_stress, STRESS_LABELS)
    ax_c.set_xlim(60.0, 100.0)
    ax_c.set_xticks([70, 80, 90, 100])
    ax_c.set_ylim(-0.55, 4.55)
    ax_c.set_xlabel("Fit retained relative to rank 25 (%)")
    ax_c.set_title("(c) Real-window stress test", loc="left", fontweight="bold", pad=10)
    ax_c.grid(axis="x", color=GRID, linewidth=0.55)
    _style_axis(ax_c)

    # Shared bottom legend covering all panels
    legend_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", markerfacecolor="white",
            markeredgecolor="#202020", markersize=6.0, label="Not triggered (a)",
        ),
        Line2D(
            [0], [0], marker="o", linestyle="none", markerfacecolor="#202020",
            markeredgecolor="#202020", markersize=6.0, label="Triggered (a)",
        ),
        Line2D(
            [0], [0], marker="o", linestyle="none", markerfacecolor=SPECTRAL_COLOR,
            markeredgecolor="white", markersize=7.0, label="Spectral only (b, c)",
        ),
        Line2D(
            [0], [0], marker="D", linestyle="none", markerfacecolor=VALVE_COLOR,
            markeredgecolor="white", markersize=6.5, label="SE safety valve (b, c)",
        ),
    ]
    figure.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=4,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.8,
    )
    return figure


def main() -> None:
    control_rows = _load_control_rows()
    stress_rows = _load_stress_rows()
    figure = build_figure(control_rows, stress_rows)

    PAPER_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png_path = PAPER_FIGURE_DIR / f"{OUTPUT_STEM}.png"
    figure.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(figure)

    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
