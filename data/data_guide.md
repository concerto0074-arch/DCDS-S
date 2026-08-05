# Data Guide

This repository does **not** ship raw Hi-C data. All datasets used in the paper
are publicly available and can be obtained from the sources below. Downloaded
files are expected under `data/raw/` (this directory is git-ignored).

## Datasets used in the paper

| Cell line | Source | Notes |
|-----------|--------|-------|
| GM12878 | [4D Nucleome Data Portal](https://data.4dnucleome.org/) | Primary dataset for the motivation and main experiments |
| K562    | Gene Expression Omnibus, [GSE63525](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE63525) | Rao et al. 2014 in situ Hi-C |
| IMR90   | [4D Nucleome Data Portal](https://data.4dnucleome.org/) | Cross-cell-line validation |

Contact matrices are used in the standard `.cool` / `.mcool` format. If a source
provides `.hic`, it can be converted with
[`hic2cool`](https://github.com/4dn-dcic/hic2cool) or
[`cooler`](https://cooler.readthedocs.io/).

## Expected layout

```
data/
└── raw/
    ├── <gm12878>.mcool
    ├── <k562>.mcool
    └── <imr90>.mcool
```

Point the pipeline at a specific matrix and chromosome, for example:

```bash
python scripts/run_pipeline.py --cool data/raw/<matrix>.cool --chrom chr21
```

## Reproducing figures without downloading data

The seven paper figures do **not** require any raw data — the exact inputs are
bundled under `figure_studio/data/`. See the main
[`README`](../README.md#reproducing-the-paper-figures) for details.

## Synthetic data (optional)

For quick smoke tests without downloading real Hi-C data, a small synthetic
contact matrix can be generated with:

```bash
python scripts/gen_synthetic_data.py
```
