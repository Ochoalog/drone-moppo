"""Calibração (§2.2) e Avaliação Pareada Completa (§2.3) do NBRP e suas 4 ablações
(DECISIONS_NBRP.md N3, N5–N9, N15–N20).

Uso no Colab (T4 GPU):
  1. Calibração na faixa de treino de Taquari S2 L3 (27 configs, 200 episódios, ~2–3 min):
     PYTHONPATH=/content/repo/src python scripts/v4_nbrp_run.py \
       --phase calibrate --out-root /content/drive/MyDrive/drone_v3 \
       --results-dir /content/drive/MyDrive/drone_v3/v4_nbrp/eval

  2. Avaliação pareada completa nos 5 cenários (1000 episódios, seeds 2024+i, ~4–6 min):
     PYTHONPATH=/content/repo/src python scripts/v4_nbrp_run.py \
       --phase eval --out-root /content/drive/MyDrive/drone_v3 \
       --results-dir /content/drive/MyDrive/drone_v3/v4_nbrp/eval

  Ou `--phase both` para calibrar, congelar e avaliar em sequência!
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dal.config import ROOT
from dal.evaluation.statistics import percentile_ci
from dal.v3.agents.baselines import StraightHighPolicy, StraightPolicy, run_policy
from dal.v3.agents.nbrp import NBRPConfig, NBRPPolicy, make_nbrp_ablations
from dal.v3.envs.realistic_env import RealisticBatchedEnv, RealisticConfig
from dal.v3.evaluation.verdicts import N_BOOT, paired_difference
from dal.v3.jobs import _episodes, load_pca, load_site_tables, restrict_to_region, work_dir
from dal.v3.sensor.specs import ALTITUDES_M

PRIOR_DIR = ROOT / "results_v3" / "prior"


def attach_prior(tables, site: str):
    """Anexa o prior de inundação 25 m pré-computado (Copernicus EMS, independente da imagem observada)."""
    p_path = PRIOR_DIR / f"{site}_prior_25m.npy"
    if not p_path.exists():
        raise FileNotFoundError(f"Prior 25 m não encontrado: {p_path}")
    t = copy.copy(tables)
    t.change_prior = np.load(p_path).astype(np.float32)
    return t


def load_canoas_uav_tables(out_root: Path, device: str):
    job = {"descriptor": "dinov2_vits14_ftA", "fold": "A", "feature": "ft"}
    directory = work_dir(out_root, "dinov2_vits14_ftA", "A")
    tables_sat, _ = load_site_tables(job, out_root, "canoas", "C1", "test", device)
    feat_cache = out_root / "v4_canoas_uav" / "features"
    obs_ok = np.load(feat_cache / "uav_obs_ok.npy")
    obs_raw = {alt: np.load(feat_cache / f"uav_obs_{alt}m.npy").astype(np.float32) for alt in ALTITUDES_M}
    pca = load_pca(directory, ALTITUDES_M)
    obs_proj = {alt: pca[alt].transform(obs_raw[alt]) for alt in ALTITUDES_M}

    tables_uav = copy.copy(tables_sat)
    tables_uav.obs_desc = obs_proj
    tables_uav.obs_ok = obs_ok
    map_has_data = (np.linalg.norm(tables_uav.map_desc[100], axis=-1) > 0.5).reshape(tables_uav.grid_shape)
    tables_uav.map_ok = tables_uav.map_ok | (obs_ok & map_has_data)
    return attach_prior(tables_uav, "canoas")


def run_calibration(out_root: Path, results_dir: Path, device: str, n_cal_episodes: int = 200) -> NBRPConfig:
    """Calibração §2.2 na faixa de treino de Taquari S2 L3 (27 configs, seeds 50000+i)."""
    print(f"\n=== CALIBRAÇÃO NBRP (§2.2) — Taquari S2 L3 TRAIN ({n_cal_episodes} episódios) ===", flush=True)
    job_l3 = {
        "descriptor": "dinov2_vits14_ftA",
        "fold": "A",
        "feature": "ft",
        "calibration_file": "calibration_noise_12.json",
        "obs_noise_sigma": 12.0,
        "obs_noise_seed": 0,
    }
    tables, _ = load_site_tables(job_l3, out_root, "taquari", "S2", "train", device)
    tables = attach_prior(tables, "taquari")
    env = RealisticBatchedEnv(tables, RealisticConfig(window_cells=128), device=device)
    seeds = [50000 + i for i in range(n_cal_episodes)]

    # Baseline Straight no treino como referência
    run_policy(env, StraightPolicy(), seeds)
    st_succ = float(env.success.float().mean())
    st_fl = float(env.false_loc.float().mean())
    print(f"  [train ref] Straight: succ={st_succ*100:.1f}% | false={st_fl*100:.1f}%", flush=True)

    rows = []
    t0 = time.time()
    for H in (4, 6, 8):
        for K in (4, 6, 8):
            for lam in (0.05, 0.2, 0.8):
                cfg = NBRPConfig(horizon=H, persist=K, top_m=8, gamma=0.95, lambda_rev=lam, use_prior=True, variant="A")
                run_policy(env, NBRPPolicy(cfg), seeds)
                succ = float(env.success.float().mean())
                fl = float(env.false_loc.float().mean())
                s_mask = env.success.cpu().numpy()
                t_succ = float(env.flight_time_s.cpu().numpy()[s_mask].mean()) if s_mask.any() else 999.0
                score = succ - fl
                rows.append({
                    "H": H, "K": K, "lambda_rev": lam,
                    "success": round(succ, 4), "false_loc": round(fl, 4),
                    "score": round(score, 4), "mean_time_succ_s": round(t_succ, 2),
                })
                print(f"  H={H} K={K} lam={lam:4.2f} -> succ={succ*100:5.1f}% | fl={fl*100:4.1f}% | score={score*100:5.1f} | t={t_succ:5.1f}s", flush=True)

    df = pd.DataFrame(rows).sort_values(["score", "mean_time_succ_s"], ascending=[False, True]).reset_index(drop=True)
    df.to_csv(results_dir / "nbrp_calibration_grid.csv", index=False)
    best = df.iloc[0]
    best_cfg = NBRPConfig(
        horizon=int(best["H"]), persist=int(best["K"]), top_m=8, gamma=0.95,
        lambda_rev=float(best["lambda_rev"]), use_prior=True, variant="A",
    )
    cal_out = {
        "best_config": asdict(best_cfg),
        "train_straight_succ": round(st_succ, 4),
        "train_best_succ": float(best["success"]),
        "train_best_false_loc": float(best["false_loc"]),
        "train_best_score": float(best["score"]),
        "n_episodes": n_cal_episodes,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (results_dir / "nbrp_calibration.json").write_text(json.dumps(cal_out, indent=2))
    print(f"\n>>> Melhor config congelada ({cal_out['elapsed_s']}s): H={best_cfg.horizon}, K={best_cfg.persist}, lam={best_cfg.lambda_rev}", flush=True)
    return best_cfg


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Ajuste de Holm-Bonferroni para lista de p-valores."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def bootstrap_p_one_sided(df: pd.DataFrame, method_a: str, method_b: str, metric: str = "success") -> tuple[float, float, float, float]:
    """Retorna (est_pp, lo_pp, hi_pp, p_one_sided_a_gt_b) via paired_difference + bootstrap de janelas."""
    d = paired_difference(df, method_a, method_b, metric, seed=20261207)
    # p-valor unilateral aproximado pela fração de réplicas <= 0 (com bootstrap por janela)
    sub_a = df[df["method"] == method_a].sort_values("episode")
    sub_b = df[df["method"] == method_b].sort_values("episode")
    diff_ep = (sub_a[metric].to_numpy(dtype=np.float64) - sub_b[metric].to_numpy(dtype=np.float64))
    wins = sub_a["window_id"].to_numpy()
    uniq_w = np.unique(wins)
    w_means = np.array([diff_ep[wins == w].mean() for w in uniq_w])
    w_counts = np.array([(wins == w).sum() for w in uniq_w], dtype=np.float64)
    rng = np.random.default_rng(20261207)
    idx = rng.integers(0, len(uniq_w), size=(N_BOOT, len(uniq_w)))
    boots = (w_means[idx] * w_counts[idx]).sum(axis=1) / w_counts[idx].sum(axis=1)
    p_val = float((boots <= 0.0).mean())
    p_val = max(p_val, 1.0 / (N_BOOT + 1))
    return round(d.estimate * 100, 2), round(d.low * 100, 2), round(d.high * 100, 2), round(p_val, 5)


def evaluate_all_scenarios(out_root: Path, results_dir: Path, cfg: NBRPConfig, device: str, n_episodes: int = 1000) -> None:
    seeds = [2024 + i for i in range(n_episodes)]
    scenarios_spec = []

    # 1. Taquari S2 L3
    job_l3 = {
        "descriptor": "dinov2_vits14_ftA", "fold": "A", "feature": "ft",
        "calibration_file": "calibration_noise_12.json", "obs_noise_sigma": 12.0, "obs_noise_seed": 0,
    }
    t_l3, _ = load_site_tables(job_l3, out_root, "taquari", "S2", "test", device)
    scenarios_spec.append(("taquari_S2_L3", attach_prior(t_l3, "taquari"), RealisticConfig(window_cells=128), "S2"))

    # 2 & 3. POA Ilhas e Centro
    job_base = {"descriptor": "dinov2_vits14_ftA", "fold": "A", "feature": "ft"}
    t_poa, _ = load_site_tables(job_base, out_root, "poa", "P1", "test", device)
    t_poa = attach_prior(t_poa, "poa")
    for reg in ("ilhas", "centro"):
        scenarios_spec.append((f"poa_{reg}_P1", restrict_to_region(t_poa, "poa", reg), RealisticConfig(window_cells=128), "P1"))

    # 4. Canoas Satélite
    t_can, _ = load_site_tables(job_base, out_root, "canoas", "C1", "test", device)
    scenarios_spec.append(("canoas_sat_C1", attach_prior(t_can, "canoas"), RealisticConfig(window_cells=128), "C1"))

    # 5. Canoas UAV Real (descritivo por bloco espacial, N20)
    t_uav = load_canoas_uav_tables(out_root, device)
    scenarios_spec.append(("canoas_uav_C1", t_uav, RealisticConfig(window_cells=40, min_window_valid=0.70), "C1"))

    all_frames = []
    summary_rows = []
    primary_tests = []

    for sc_name, tables, env_cfg, sc_code in scenarios_spec:
        print(f"\n=== Avaliação Pareada: {sc_name} ({n_episodes} episódios) ===", flush=True)
        env = RealisticBatchedEnv(tables, env_cfg, device=device)
        env_alt = RealisticBatchedEnv(
            tables,
            RealisticConfig(window_cells=env_cfg.window_cells, min_window_valid=env_cfg.min_window_valid, altitude_actions=True),
            device=device,
        )

        policies = [("straight", StraightPolicy(), env), ("straight_150", StraightHighPolicy(), env_alt)]
        for pname, pol in make_nbrp_ablations(cfg).items():
            policies.append((pname, pol, env))

        sc_frames = []
        for pname, pol, e_use in policies:
            t0 = time.time()
            run_policy(e_use, pol, seeds)
            df = _episodes(e_use, pname, -1, sc_name, sc_code).assign(split="test", mode="—")
            df["window_id"] = df["window_r0"].astype(str) + "_" + df["window_c0"].astype(str)
            sc_frames.append(df)
            succ = df["success"].mean() * 100
            fl = df["false_loc"].mean() * 100
            t_s = df.loc[df["success"], "flight_time_s"].mean() if df["success"].any() else float("nan")
            # Curva Sucesso x Orçamento (60, 120, 180 s)
            s60 = (df["success"] & (df["flight_time_s"] <= 60.0)).mean() * 100
            s120 = (df["success"] & (df["flight_time_s"] <= 120.0)).mean() * 100
            s180 = (df["success"] & (df["flight_time_s"] <= 180.0)).mean() * 100
            summary_rows.append({
                "scenario": sc_name, "method": pname,
                "success_pct": round(succ, 2), "false_loc_pct": round(fl, 2),
                "mean_time_succ_s": round(t_s, 1),
                "succ_60s": round(s60, 1), "succ_120s": round(s120, 1), "succ_180s": round(s180, 1),
            })
            print(f"  {pname:18s}: succ={succ:5.1f}% | false={fl:4.1f}% | t={t_s:5.1f}s | @120s={s120:4.1f}% ({time.time()-t0:.1f}s)", flush=True)

        sc_df = pd.concat(sc_frames, ignore_index=True)
        sc_df.to_csv(results_dir / f"episodes_{sc_name}.csv", index=False)
        all_frames.append(sc_df)

        # Teste primário NBRP vs Straight (100 m) nos 4 cenários de satélite (§2.3)
        if sc_name != "canoas_uav_C1":
            ds, ds_lo, ds_hi, p_raw = bootstrap_p_one_sided(sc_df, "nbrp", "straight", "success")
            dfl, dfl_lo, dfl_hi, _ = bootstrap_p_one_sided(sc_df, "nbrp", "straight", "false_loc")
            primary_tests.append({
                "scenario": sc_name,
                "delta_succ_pp": ds, "ci_succ": [ds_lo, ds_hi], "p_raw": p_raw,
                "delta_false_pp": dfl, "ci_false": [dfl_lo, dfl_hi],
                "non_inferior_false_loc": bool(dfl_hi <= 2.0),
            })
        else:
            # N20: Canoas UAV real descritivo por bloco espacial (W: col0<=115, E1: 245<=col0<=265, E2: col0>=270)
            blocks = {}
            for bname, mask_fn in [
                ("W", lambda d: d["window_c0"] <= 115),
                ("E1", lambda d: (d["window_c0"] >= 245) & (d["window_c0"] <= 265)),
                ("E2", lambda d: d["window_c0"] >= 270),
            ]:
                sub_b = sc_df[mask_fn(sc_df)]
                if len(sub_b) == 0:
                    continue
                ds_b, lo_b, hi_b, _ = bootstrap_p_one_sided(sub_b, "nbrp", "straight", "success")
                dfl_b, flo_b, fhi_b, _ = bootstrap_p_one_sided(sub_b, "nbrp", "straight", "false_loc")
                blocks[bname] = {
                    "n_episodes_per_method": int(sub_b[sub_b["method"] == "straight"].shape[0]),
                    "straight_succ_pct": round(float(sub_b[sub_b["method"] == "straight"]["success"].mean() * 100), 1),
                    "nbrp_succ_pct": round(float(sub_b[sub_b["method"] == "nbrp"]["success"].mean() * 100), 1),
                    "delta_succ_pp": ds_b, "ci_succ": [lo_b, hi_b],
                    "delta_false_pp": dfl_b, "ci_false": [flo_b, fhi_b],
                }
            (results_dir / "canoas_uav_blocks_n20.json").write_text(json.dumps({
                "note": "evidência descritiva, ~3 regiões independentes (N20)",
                "blocks": blocks,
            }, indent=2))
            print(f"  [Canoas UAV blocos N20]: {json.dumps(blocks)}", flush=True)

        del env, env_alt

    # Ajuste de Holm-Bonferroni nos 4 cenários de satélite (§2.3)
    p_adj = holm_bonferroni([t["p_raw"] for t in primary_tests])
    for t, pa in zip(primary_tests, p_adj):
        t["p_holm"] = round(pa, 5)
        t["win"] = bool((t["ci_succ"][0] > 0.0) and (pa < 0.05) and t["non_inferior_false_loc"])

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(results_dir / "nbrp_summary.csv", index=False)
    verdict_out = {"config": asdict(cfg), "primary_holm_satellite": primary_tests}
    (results_dir / "nbrp_verdicts.json").write_text(json.dumps(verdict_out, indent=2))

    print("\n================ NBRP EVALUATION SUMMARY ================")
    print(sum_df.to_string(index=False))
    print("\n================ PRIMARY HOLM TESTS (§2.3) ================")
    for t in primary_tests:
        print(f"  {t['scenario']:15s}: Δsucc={t['delta_succ_pp']:+5.2f} {t['ci_succ']} | p_holm={t['p_holm']:.4f} | Δfl={t['delta_false_pp']:+4.2f} {t['ci_false']} | WIN={t['win']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phase", choices=("calibrate", "eval", "both"), required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--n-episodes", type=int, default=1000)
    parser.add_argument("--n-cal-episodes", type=int, default=200)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    cal_path = args.results_dir / "nbrp_calibration.json"

    if args.phase in ("calibrate", "both"):
        cfg = run_calibration(args.out_root, args.results_dir, args.device, args.n_cal_episodes)
    else:
        if cal_path.exists():
            cfg = NBRPConfig(**json.loads(cal_path.read_text())["best_config"])
        else:
            cfg = NBRPConfig()
            print("Aviso: nbrp_calibration.json não encontrado; usando NBRPConfig padrão.", flush=True)

    if args.phase in ("eval", "both"):
        evaluate_all_scenarios(args.out_root, args.results_dir, cfg, args.device, args.n_episodes)


if __name__ == "__main__":
    main()
