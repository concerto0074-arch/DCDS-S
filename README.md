# LoopSE / DCDS-S

**Adaptive Rank Selection for Hi-C Low-Rank Background Modeling via Spectral-Decay Probing and a Structural-Entropy Safety Valve**

This repository contains the reference implementation and the figure-generation
scripts for the paper above. It provides (1) a tensor-based Hi-C contact-matrix
modeling pipeline (`loopse`) and (2) a self-contained figure studio that
reproduces all seven figures reported in the paper.

---

## Overview

In low-rank background modeling of Hi-C contact tensors, the optimal truncation
rank varies across genomic regions, yet determining it normally requires an
expensive full decomposition first — a circular dependency. This project
implements a two-stage adaptive rank-selection framework:

- **Stage 1 — Spectral-decay probing.** A randomized Tucker decomposition at a
  minimal trial rank with large oversampling yields both a denoised background
  and the singular-value spectrum.
- **Stage 2 — Effective-rank estimation.** The spectrum is used as a probe to
  compute a per-region continuous effective rank `r_eff` from a spectral-energy
  retention criterion motivated by the per-mode error bound.
- **Structural-entropy safety valve.** Structural entropy enters the decision
  chain as a topological safety valve that raises the rank floor when the
  region topology is diffuse, preventing underestimation of complex regions.

The surrounding `loopse` package additionally implements the downstream
components used for validation (tensor decomposition, manifold denoising,
signal fusion, TAD/structural-entropy analysis, and a HiCCUPS-style loop
detector) so that the full processing chain is reproducible end to end.

---

## Repository structure

```
.
├── src/loopse/          # Core library
│   ├── tensor_engine.py       # Randomized tensor decomposition + super-resolution
│   ├── struct_entropy.py      # Structural entropy & hierarchical TAD analysis
│   ├── manifold_denoise.py    # TAD-constrained manifold denoising
│   ├── fusion_engine.py       # Information-theoretic signal fusion
│   ├── loop_detector.py       # HiCCUPS-style multi-criterion loop detection
│   ├── evaluator.py           # Benchmarking against gold-standard loop sets
│   ├── tensor_convergence.py  # Convergence & error-bound diagnostics
│   ├── service/               # Pipeline orchestration & reporting
│   ├── repository/            # Hi-C matrix / result I/O
│   ├── schema/                # Typed configuration & pipeline schemas
│   └── utils/                 # APA, config loading, logging helpers
├── figure_studio/       # Standalone scripts reproducing the 7 paper figures
│   ├── data/                  # Bundled figure data (self-contained)
│   ├── plot_fig1..7_*.py      # One script per figure
│   └── plot_all.py            # Run all figures at once
├── config/              # Pipeline configuration presets (YAML)
├── scripts/             # CLI entry points (pipeline runner, data helpers)
├── tests/               # Unit / integration tests (pytest)
├── data/                # Data acquisition guide (no raw data shipped)
├── pyproject.toml
└── requirements.txt
```

---

## Installation

Requires **Python ≥ 3.10**.

```bash
# (optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# install dependencies
pip install -r requirements.txt

# install the package in editable mode
pip install -e .
```

---

## Reproducing the paper figures

All seven figures are reproducible **without downloading any external data** —
the required inputs are bundled under `figure_studio/data/`.

```bash
cd figure_studio
python plot_all.py            # regenerate all 7 figures
python plot_all.py 1 4 6      # regenerate only figures 1, 4, 6
```

Outputs are written to `figure_studio/output/` with filenames matching the
paper's `figures/` directory.

| Figure | Script | Content |
|--------|--------|---------|
| 1 | `plot_fig1_se_comparison_heatmap.py` | Spatial heterogeneity of low-rank compressibility |
| 2 | `plot_fig2_error_bound.py` | Empirical vs. theoretical per-mode error bound |
| 3 | `plot_fig3_entropy_kl.py` | Structural entropy & KL-based diagnosis |
| 4 | `plot_fig4_spectral_adaptive.py` | Spectral-decay-driven adaptive rank selection |
| 5 | `plot_fig5_epsilon_sensitivity.py` | Sensitivity to the energy-retention threshold |
| 6 | `plot_fig6_safety_valve.py` | Structural-entropy safety-valve behavior |
| 7 | `plot_fig7_reff_radar.py` | Cross-cell-line effective-rank comparison |

To regenerate the bundled figure data from raw pipeline outputs, see
`figure_studio/export_data.py`.

---

## Running the pipeline

The end-to-end pipeline can be run on any Hi-C contact matrix in `.cool`/`.mcool`
format (see `data/data_guide.md` for how to obtain the datasets used in the
paper):

```bash
python scripts/run_pipeline.py \
    --cool  data/raw/<matrix>.cool \
    --chrom chr21 \
    --config config/default.yaml
```

Configuration presets live in `config/`:

- `default.yaml` — balanced defaults with adaptive rank selection enabled.
- `strict.yaml`  — a more conservative filtering profile.

---

## Tests

```bash
pytest
```

---

## Data availability

No raw Hi-C data is shipped with this repository. The datasets used in the
paper (GM12878, K562, IMR90) are publicly available from the 4D Nucleome Data
Portal and the Gene Expression Omnibus (GSE63525). See
[`data/data_guide.md`](data/data_guide.md) for exact accessions and download
instructions.

---

## Citation

If you use this code, please cite the accompanying paper:

> Zhang S., Luo Q., Hou C. *Adaptive Rank Selection for Hi-C Low-Rank
> Background Modeling via Spectral-Decay Probing and a Structural-Entropy
> Safety Valve.*

---

## License

Released under the [MIT License](LICENSE).
