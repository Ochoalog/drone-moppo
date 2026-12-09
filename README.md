# Active Localization for Post-Flood UAVs (RL Final Project)

This repository contains the complete code, configurations, versioned experimental results, reproducibility scripts, Google Colab notebook, and paper sources for our Reinforcement Learning study on **GNSS-denied active visual localization for UAVs over post-flood terrain** (Rio Grande do Sul, Brazil — May 2024 floods).

> **Materials & Videos:** Compiled PDF, trajectory videos (Taquari and Porto Alegre), and data links are available in the [Google Drive folder](https://drive.google.com/drive/folders/1y9CzRhfPvnAhOAU3VMk45fPU-kOLHR1o).

---

## Research Summary

A UAV flies without GNSS over a flooded region carrying only an **outdated pre-flood satellite map** and a downward-looking camera. At each step, a **Bayesian histogram filter** updates a belief map $b_t$ over candidate locations, and a **policy** $\pi(a_t \mid b_t)$ chooses the next movement.

We evaluate **when learning an active localization policy (PPO / MOPPO) actually pays off** compared to simple heuristics (*Straight*, *Straight 150 m*, *Lawnmower*, *Greedy information gain*, *Random*):

1. **Hand-crafted perception (50 m grid — Taquari & Porto Alegre):** Under weak hand-crafted descriptors, PPO beats simple heuristics in Taquari S2 (post-flood) and transfers zero-shot to Porto Alegre, though hierarchical confidence intervals (seeds $\to$ windows) show that episode-level CIs overstate precision.
2. **Multi-Objective PPO (MOPPO — Negative Result):** Preference-conditioned MOPPO fails its conditioning gate under our training budget and does not improve expected utility (EUM) over standard PPO.
3. **Realistic perception (25 m grid, multi-altitude — DINOv2 + InfoNCE fine-tuning):** With a strong fine-tuned visual descriptor, Taquari hits a **ceiling** (random motion already succeeds in >93% of test episodes), so 0/30 PPO runs pass the learning gate.
4. **Controlled-ambiguity sweep ($L_0 \to L_3$) & zero-shot Canoas:** Injecting controlled Gaussian noise $\sigma$ into observation descriptors (never into the map) reveals a key finding: as ambiguity grows, **PPO learns to beat random motion** (+10.3 p.p. at $L_3$, 5/5 runs pass the gate), **but the simple straight-line heuristic at 150 m gains even more** (99.6% at $L_3$). Real ambiguity in Canoas (zero-shot) exhibits the same pattern.

---

## Repository Structure

```text
.
├── colab/
│   ├── active_localization_complete.ipynb   # Complete self-contained Colab notebook (setup → PPO → paper figures)
│   ├── jobs.csv                             # Complete registry of GPU experiment jobs
│   ├── specs/                               # Crop specification metadata & hashes
│   └── README.md                            # Colab execution guide
├── configs/
│   ├── handcrafted/                         # 50 m grid configs (Taquari S1/S2 & Porto Alegre)
│   ├── multi_objective/                     # MOPPO configs (default & stochastic evaluation)
│   └── realistic/                           # 25 m multi-altitude DINOv2 + PPO + ambiguity sweep configs
├── docs/
│   └── README.md                            # Glossary of scenarios, metrics, and experimental protocol
├── paper/
│   ├── main.tex                             # Paper entry point (IEEEtran; content ready for template migration)
│   ├── sections/                            # Paper sections (abstract through appendix)
│   ├── numbers.tex                          # Auto-generated LaTeX macros (262 numbers — never edited by hand)
│   ├── tables/                              # Versioned CSVs and auto-generated LaTeX tables
│   ├── figures/                             # Auto-generated PDF/PNG figures (Fig. 1, Fig. 2, Fig. 3)
│   ├── make_figures.py                      # One-command reproduction of all macros, tables, and figures
│   ├── make_numbers.py                      # Generates paper/numbers.tex from versioned results/
│   ├── make_tables.py                       # Generates all LaTeX tables in paper/tables/
│   └── README.md                            # Paper build & verification guide
├── results/
│   ├── handcrafted_taquari/                 # 50 m Taquari paired tests & saved trajectories
│   ├── handcrafted_poa/                     # 50 m Porto Alegre zero-shot evaluation
│   ├── change_analysis/                     # Map–observation change index & false-localization mechanism
│   ├── multi_objective/                     # MOPPO stochastic verdicts & EUM
│   └── realistic/                           # 25 m DINOv2 retrieval, calibration, baselines & ambiguity sweep
├── scripts/                                 # Descriptive analysis, parity check, and verdict scripts (see scripts/README.md)
├── src/dal/
│   ├── *.py                                 # Hand-crafted 50 m simulator, POA & MOPPO modules
│   ├── evaluation/statistics.py             # Hierarchical bootstrap (seeds → windows) & Holm correction
│   └── realistic/                           # 25 m multi-altitude simulator, DINOv2, InfoNCE, batched GPU PPO
└── tests/                                   # Unit and integration test suite (pytest)
```

---

## Quick Start

### 1. Environment Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --no-deps -e .
pip install numpy scipy pandas matplotlib pyyaml pillow gymnasium torch rasterio pyproj pyarrow timm pytest
```

> **Note for Google Colab (Python 3.13):** Installing with `--no-deps -e .` avoids the upstream `rliable` / NumPy 2 conflict. See [`colab/active_localization_complete.ipynb`](colab/active_localization_complete.ipynb).

### 2. Reproduce Every Number, Table, and Figure in the Paper

```bash
PYTHONPATH=src python paper/make_figures.py
```

This single command regenerates:
- `paper/numbers.tex` (all **262** LaTeX macros cited in the manuscript)
- `paper/tables/tab2_v1.tex`, `tab3_e.tex`, `tab_v3_baselines.tex`, `tab_verdicts.tex`
- `paper/figures/fig1_overview.pdf`, `fig2_difficulty.pdf`, `fig3_ambiguity_sweep.pdf`

### 3. Run the Test Suite

```bash
PYTHONPATH=src pytest -q
```

---

## Glossary of Paper Terms

| Paper Term | Meaning |
|---|---|
| **Taquari S1 / S2** | 3.2 × 3.2 km windows over Vale do Taquari (RS). **S1**: pre-flood map vs. pre-flood observation. **S2**: pre-flood map (Oct 2023) vs. post-flood observation (May 2024). |
| **Porto Alegre P1 (Center / Islands)** | Zero-shot transfer regions in Porto Alegre under May 2024 post-flood imagery. |
| **Canoas C1** | Post-flood urban/flooded test region in Canoas (RS), used for realistic baselines and zero-shot ambiguity evaluation. |
| **Learning Gate** | Pre-specified check at 25% of PPO training verifying that the policy outperforms random motion on training windows before full evaluation. |
| **Ambiguity Levels ($L_0 \to L_3$)** | Controlled Gaussian observation noise scales ($\sigma = 0$ at $L_0$, increasing monotonically across $L_1, L_2, L_3$) selected strictly on training windows to sweep perception difficulty. |
| **Hierarchical Bootstrap** | Resampling over seeds $\to$ spatial windows (never assuming episodes on the same window are independent) for 95% confidence intervals. |
