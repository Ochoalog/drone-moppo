# Google Colab Notebook & GPU Job Registry

## Main Notebook

- **[`active_localization_complete.ipynb`](active_localization_complete.ipynb)**: Self-contained, didactic notebook covering the entire pipeline **up to PPO** (matching the RL course paper):
  1. Colab setup (Drive mount, branch `main` clone, dependency install without the Python 3.13 `rliable` conflict).
  2. Overview of the active localization loop (Fig. 1).
  3. Hand-crafted 50 m study (Taquari S1/S2 & Porto Alegre zero-shot): training commands + real results.
  4. Multi-Objective PPO (MOPPO) negative result: training/stochastic eval commands + verdicts & EUM.
  5. Realistic 25 m multi-altitude simulator (DINOv2 ViT-S/14 + InfoNCE contrastive fine-tuning): crop extraction, fine-tuning, calibration, baselines across 5 sites, and Fig. 2.
  6. Batched GPU PPO training & learning gate ceiling at $L_0$.
  7. Controlled-ambiguity sweep ($L_0 \to L_3$) & zero-shot Canoas: noise scan, level selection, 5-seed PPO training, paired evaluation, Table III, and Fig. 3.
  8. Full reproduction of `paper/numbers.tex`, tables, and figures.

## Supporting Files

- `jobs.csv`: Complete manifest of all 133 GPU jobs (extraction, contrastive fine-tuning, calibration, PPO matrix, and ambiguity sweep) with their exact YAML paths under `configs/realistic/jobs/`.
- `specs/`: Crop specification metadata (`crop_manifest.json`, `legacy_50m.parquet`, `legacy_50m_masks.npz`, `legacy_50m_check.json`) used to guarantee identical pixels across descriptor comparisons.

## External Data & Videos

Compiled PDF, trajectory videos, and archived artifacts are hosted in the [Google Drive folder](https://drive.google.com/drive/folders/1y9CzRhfPvnAhOAU3VMk45fPU-kOLHR1o).
