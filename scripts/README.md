# Analysis, Verification & Experiment Scripts

Every script in `scripts/` has a self-explanatory name reflecting its exact role in the pipeline:

| Script | Purpose |
|---|---|
| `analyze_mechanism.py` | Tests whether false localizations occur at cells that were distinctive on the pre-flood map (M1). |
| `best_descriptor.py` | Selects the best hand-crafted visual descriptor on validation windows. |
| `check_cpu_gpu_parity.py` | Verifies numerical parity between the reference CPU realistic environment and the batched GPU environment. |
| `compute_ambiguity_verdicts.py` | Aggregates the controlled-ambiguity sweep ($L_0 \to L_3$) and zero-shot Canoas results into `curve.csv`, `table3.csv`, `verdicts.json`, and Fig. 3. |
| `compute_mo_verdicts.py` | Computes MOPPO hypotheses (H4–H7) and Expected Utility Metric (EUM) under stochastic evaluation. |
| `compute_realistic_verdicts.py` | Computes pre-specified verdicts for the realistic DINOv2 evaluation suite. |
| `compute_retrieval_verdict.py` | Evaluates top-1 retrieval improvement of fine-tuned DINOv2 over the hand-crafted descriptor. |
| `diagnose_mo_conditioning.py` | Probes action divergence across preference weights to diagnose MOPPO conditioning collapse. |
| `evaluate_mo_presets.py` | Evaluates MOPPO preference presets (uniform, fast, safe) against fixed-weight PPO baselines. |
| `evaluate_mo_stochastic.py` | Runs stochastic (sampled-action) evaluation across the 37-weight preference grid. |
| `evaluate_retrieval.py` | Computes window-level top-1 / top-5 visual retrieval statistics. |
| `export_handcrafted_spec.py` | Exports exact 50 m crop specifications for fair pixel-level descriptor comparisons. |
| `extract_handcrafted_local.py` | Extracts hand-crafted descriptors locally on CPU from exported crop specs. |
| `generate_ambiguity_jobs.py` | Generates YAML job configs for the $L_1$–$L_3$ PPO training and evaluation runs from `noise_levels.json`. |
| `make_canonical_tables.py` | Builds canonical summary CSVs (`paper/tables/v1_rq1_taquari.csv`, `v1_rq1_poa.csv`, `v1_rq3_mo.csv`). |
| `probe_dinov2_pooling.py` | Benchmarks DINOv2 pooling variants (CLS, GeM, 4×4 spatial grid) on retrieval. |
| `rasterize_flood_prior.py` | Rasterizes EMSR720 flood-extent polygons into 25 m prior grids for Taquari, Porto Alegre, and Canoas. |
| `recompute_verdicts_hierarchical.py` | Recomputes Taquari and Porto Alegre hypothesis verdicts using hierarchical bootstrap CIs (seeds $\to$ windows). |
| `sanity_check.py` | Runs quick data and pipeline sanity checks. |
| `select_ambiguity_levels.py` | Selects monotone observation-noise scales ($\sigma$ for $L_1, L_2, L_3$) strictly from training-window random success. |
