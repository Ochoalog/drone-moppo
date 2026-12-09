# Paper Sources & Reproducibility

This directory contains the LaTeX manuscript and the automated scripts that generate **every single number, table, and figure** directly from versioned CSV/JSON files in `results/` and `paper/tables/`.

## Regenerate All Paper Artifacts

From the repository root:

```bash
PYTHONPATH=src python paper/make_figures.py
```

This runs, in order:
1. `paper/make_numbers.py` → writes `paper/numbers.tex` (262 LaTeX macros; never edit manually).
2. `paper/make_tables.py` → writes `paper/tables/tab2_v1.tex`, `tab3_e.tex`, `tab_v3_baselines.tex`, `tab_verdicts.tex`, and `v3_baselines.csv`.
3. `paper/make_fig1_overview.py` → generates `paper/figures/fig1_overview.pdf` (and `.png`).
4. `paper/make_fig2_difficulty.py` → generates `paper/figures/fig2_difficulty.pdf` (and `.png`).
5. `dal.realistic.reporting.figures.figure_3` → generates `paper/figures/fig3_ambiguity_sweep.pdf`.

## Compile the Manuscript

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

> **Template Migration Note:** All text sections live in `paper/sections/` and reference numerical values exclusively through macros defined in `paper/numbers.tex`, making it straightforward to move the content into any LaTeX template without transcription errors.
