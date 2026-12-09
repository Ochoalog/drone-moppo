# Methodology & Experimental Protocol

This document summarizes the experimental protocol, statistical conventions, and design choices used across the paper.

## 1. Environments & Datasets

All imagery comes from Maxar/OpenAerialMap satellite orthomosaics covering the May 2024 Rio Grande do Sul floods (CC BY-NC 4.0):

- **Hand-crafted study (50 m grid):** $64 \times 64$ cell windows ($3.2 \times 3.2\text{ km}$), single altitude (150 m camera footprint), 8 cardinal/diagonal actions.
  - **Taquari S1:** pre-flood map vs. pre-flood observation.
  - **Taquari S2:** pre-flood map (Oct 2023) vs. post-flood observation (May 2024).
  - **Porto Alegre P1 (Center & Islands):** zero-shot transfer evaluation.
- **Realistic study (25 m grid):** $128 \times 128$ cell windows ($3.2 \times 3.2\text{ km}$), 3 altitudes (60 m, 100 m, 150 m), $K = 4$ geometric/photometric observation variants per cell, DINOv2 ViT-S/14 backbone with InfoNCE contrastive fine-tuning on Taquari Fold A training band only.
  - Evaluated across 5 real targets: Taquari S1, Taquari S2, Canoas C1, Porto Alegre Islands P1, Porto Alegre Center P1.

## 2. Belief Filter & Stopping Criterion

A Bayesian histogram filter maintains a posterior distribution $b_t$ over all valid cells in the window:
$$b'(c) \propto b(c \ominus a_t)\,\exp(\beta\,z_t^\top m_c)$$
The episode stops when at least $90\%$ of belief mass lies within a $100\text{ m}$ radius of the posterior mode:
- **Success:** mode is within $100\text{ m}$ of true UAV position.
- **False localization:** filter stops with mode $> 100\text{ m}$ from true position.
- **Timeout:** episode reaches maximum step budget without converging.

## 3. Paired Evaluation & Hierarchical Statistics

- All methods (PPO, MOPPO, Straight, Straight 150 m, Lawnmower, Greedy information gain, Random) are evaluated on the **exact same paired episodes** (seeds `2024 + i`, $N = 1000$ episodes per target).
- Confidence intervals (95%) are computed via **hierarchical bootstrap** (`src/dal/evaluation/statistics.py`): resampling seeds at the outer level and spatial windows at the inner level, accounting for correlation among episodes sharing the same map window.

## 4. Learning Gate & Controlled-Ambiguity Sweep

- Every PPO run in the realistic environment is checked at 25% of training against random motion on training windows (**learning gate**).
- Because fine-tuned DINOv2 pushes random-motion success above 93% on Taquari ($L_0$), 0/30 main-matrix PPO runs passed the gate.
- To study active localization without ceiling effects, we added Gaussian noise of scale $\sigma$ strictly to observation descriptors (never to the map), chose three monotone levels ($L_1, L_2, L_3$) solely from training-window random success (`scripts/select_ambiguity_levels.py`), and trained 5 PPO seeds per level.
