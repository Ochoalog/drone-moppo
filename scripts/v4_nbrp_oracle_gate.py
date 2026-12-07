"""Gate Go/No-Go do Oracle (DECISIONS_NBRP.md §2.1, N1, N2, N4, N19, N20).

Executa ANTES de implementar o NBRP nos cenários reais (1000 episódios pareados, seeds 2024+i):
  1. Straight (100 m) padrão (baseline)
  2. Controle Nulo (N2): best-of-8 da Straight com o MESMO rumo e 8 sementes de ruído (deriva + variantes)
  3. Oracle no ponto de troca (N4, N19): Straight até massa(top-8 picos >100 m) >= 0.5 OU t >= 8 passos,
     e então best-of-8 rumos retos com o MESMO ruído de observação/odometria
  4. Oracle em t=0 (referência): best-of-8 rumos retos desde o início com o mesmo ruído

Aplica automaticamente a regra de decisão pré-especificada (§2.1):
  - PLANO_PRINCIPAL (primário = sucesso): Δ_s = oracle(troca) - controle_nulo >= 5 p.p. em >= 3/5 cenários
  - PLANO_B (primário = curva Sucesso x Orçamento): senão, Δ_t (redução relativa da mediana do tempo) >= 20% em >= 3/5
  - CONFIRMACAO: senão, cobertura sem revisita domina (Straight ≈ oracle)
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dal.v3.agents.baselines import BatchedPolicy, StraightPolicy, _DIRECTION_INDEX, run_policy
from dal.v3.envs.realistic_env import HORIZONTAL_DIRECTIONS, RealisticBatchedEnv, RealisticConfig, sample_drift
from dal.v3.jobs import load_pca, load_site_tables, restrict_to_region, work_dir
from dal.v3.sensor.specs import ALTITUDES_M

TAU = 0.5       # N19: limiar de massa das top-M hipóteses
TOP_M = 8       # N19: M = 8 no gatilho
T0_STEPS = 8    # N19: T0 = 8 passos (400 m)
MIN_PEAK_SEP_CELLS = 4  # > 100 m na grade de 25 m


def top_m_peak_mass(belief: torch.Tensor, m: int = TOP_M, min_sep: int = MIN_PEAK_SEP_CELLS) -> torch.Tensor:
    """Massa somada dos top-M picos locais da crença separados por > 100 m (vetorizado em lote)."""
    # belief: (N, H, W)
    n, h, w = belief.shape
    # Max-pool 2D de raio min_sep para selecionar picos locais ou supressão gulosa rápida
    b_work = belief.clone()
    total = torch.zeros(n, dtype=belief.dtype, device=belief.device)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=belief.device),
        torch.arange(w, device=belief.device),
        indexing="ij",
    )
    r2 = float(min_sep * min_sep)
    for _ in range(m):
        flat = b_work.view(n, -1)
        vals, idx = flat.max(dim=1)
        total += vals
        pr = (idx // w).view(n, 1, 1)
        pc = (idx % w).view(n, 1, 1)
        near = ((yy.view(1, h, w) - pr) ** 2 + (xx.view(1, h, w) - pc) ** 2) <= r2
        b_work = b_work.masked_fill(near, 0.0)
    return total


class FixedHeadingStraightPolicy(BatchedPolicy):
    """Oracle em t=0: voa desde o início na direção fixa `dir_idx` (0..7) com rebatimento na borda."""

    def __init__(self, dir_idx: int):
        self.dir_idx = int(dir_idx)

    def reset(self, env: RealisticBatchedEnv, seeds: list[int]) -> None:
        super().reset(env, seeds)
        d = HORIZONTAL_DIRECTIONS[self.dir_idx]
        self.direction = np.tile(np.array(d, dtype=np.int64), (len(seeds), 1))

    def act(self, env: RealisticBatchedEnv) -> torch.Tensor:
        blocked = env.blocked_axes.cpu().numpy()
        self.direction = np.where(blocked, -self.direction, self.direction)
        return torch.tensor([_DIRECTION_INDEX[tuple(d)] for d in self.direction])


class SwitchPointStraightPolicy(StraightPolicy):
    """Oracle no ponto de troca (N4, N19): Straight idêntica até massa(top-8) >= 0.5 ou t >= 8;
    no ponto de troca, muda o rumo para `target_dir_idx` (0..7) e segue reto com rebatimento."""

    def __init__(self, target_dir_idx: int, tau: float = TAU, top_m: int = TOP_M, t0: int = T0_STEPS):
        self.target_dir_idx = int(target_dir_idx)
        self.tau = float(tau)
        self.top_m = int(top_m)
        self.t0 = int(t0)

    def reset(self, env: RealisticBatchedEnv, seeds: list[int]) -> None:
        super().reset(env, seeds)
        self.switched = np.zeros(len(seeds), dtype=bool)
        self.target_dir = np.array(HORIZONTAL_DIRECTIONS[self.target_dir_idx], dtype=np.int64)

    def act(self, env: RealisticBatchedEnv) -> torch.Tensor:
        not_yet = ~self.switched
        if not_yet.any():
            t_cur = env.t.cpu().numpy()
            idx_ny = np.nonzero(not_yet)[0]
            mass_ny = top_m_peak_mass(env.belief[idx_ny], m=self.top_m).cpu().numpy()
            trigger_ny = (mass_ny >= self.tau) | (t_cur[idx_ny] >= self.t0)
            if trigger_ny.any():
                hit = idx_ny[trigger_ny]
                self.direction[hit] = self.target_dir
                self.switched[hit] = True
        return super().act(env)


def run_null_control_k(env: RealisticBatchedEnv, seeds: list[int], noise_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Roda Straight com o MESMO rumo/janela/partida de `seeds`, mas com semente de ruído `noise_k` (N2)."""
    policy = StraightPolicy()
    env.reset(seeds)
    policy.reset(env, seeds)
    if noise_k > 0:
        # Substitui APENAS deriva de odometria e variantes de observação; janela, partida e rumo ficam idênticos!
        n_steps = env.cfg.max_steps
        n_var = env.obs_desc[env.cfg.altitudes_m[0]].shape[0]
        scales, headings, variants = [], [], []
        for s in seeds:
            rng = np.random.default_rng(s + 100_000 * noise_k)
            sc, hd = sample_drift(rng, n_steps, env.cfg.drift_fraction)
            scales.append(sc)
            headings.append(hd)
            variants.append(rng.integers(n_var, size=n_steps + 1))
        env.scale_error = torch.tensor(np.array(scales), dtype=torch.float64, device=env.device)
        env.heading_error = torch.tensor(np.array(headings), dtype=torch.float64, device=env.device)
        env.variants = torch.tensor(np.array(variants), dtype=torch.long, device=env.device)
        # Recalcula a observação inicial t=0 com a nova variante de ruído
        valid = env.win_map_ok.to(env.dtype)
        env.belief = valid / valid.sum(dim=(1, 2), keepdim=True).clamp(min=1)
        env.done.zero_()
        env.success.zero_()
        env.false_loc.zero_()
        env._observe(torch.ones(env.n, dtype=torch.bool, device=env.device))

    while not bool(env.done.all()):
        env.step(policy.act(env))
    return env.success.cpu().numpy(), env.flight_time_s.cpu().numpy()


def best_of_8(succ_mat: np.ndarray, time_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Regra §2.1: melhor rumo/tentativa = sucesso sem falsa loc.; entre sucessos, o menor tempo."""
    # succ_mat, time_mat: (8, N)
    any_succ = succ_mat.any(axis=0)
    masked_time = np.where(succ_mat, time_mat, np.inf)
    best_time = masked_time.min(axis=0)
    best_time = np.where(any_succ, best_time, np.nan)
    return any_succ, best_time


def evaluate_scenario(name: str, tables, cfg: RealisticConfig, seeds: list[int], device: str) -> dict:
    t0 = time.time()
    n = len(seeds)
    print(f"\n=== Cenário: {name} (W={cfg.window_cells}, min_valid={cfg.min_window_valid}, device={device}) ===", flush=True)

    # Cria o ambiente UMA única vez por cenário (evita 24x cópias de descritores para a GPU!)
    env = RealisticBatchedEnv(tables, cfg, device=device)

    # 1. Straight padrão (k=0) + Controle Nulo (k=0..7, mesmo rumo, 8 sementes de ruído)
    null_succ_mat = np.zeros((8, n), dtype=bool)
    null_time_mat = np.zeros((8, n), dtype=np.float64)
    for k in range(8):
        s_k, t_k = run_null_control_k(env, seeds, k)
        null_succ_mat[k] = s_k
        null_time_mat[k] = t_k
    straight_succ, straight_time = null_succ_mat[0], null_time_mat[0]
    null_best_succ, null_best_time = best_of_8(null_succ_mat, null_time_mat)
    print(f"  [1/3 Null-8]       done em {time.time() - t0:.1f}s | Straight={straight_succ.mean()*100:.1f}% | Null-8={null_best_succ.mean()*100:.1f}%", flush=True)

    # 2. Oracle no ponto de troca (N4, N19) — ruído fixo (seeds), 8 rumos após troca
    t1 = time.time()
    sw_succ_mat = np.zeros((8, n), dtype=bool)
    sw_time_mat = np.zeros((8, n), dtype=np.float64)
    for d in range(8):
        run_policy(env, SwitchPointStraightPolicy(d), seeds)
        sw_succ_mat[d] = env.success.cpu().numpy()
        sw_time_mat[d] = env.flight_time_s.cpu().numpy()
    sw_best_succ, sw_best_time = best_of_8(sw_succ_mat, sw_time_mat)
    print(f"  [2/3 Oracle-sw]    done em {time.time() - t1:.1f}s | Oracle(switch)={sw_best_succ.mean()*100:.1f}%", flush=True)

    # 3. Oracle em t=0 (referência) — ruído fixo (seeds), 8 rumos desde t=0
    t2 = time.time()
    t0_succ_mat = np.zeros((8, n), dtype=bool)
    t0_time_mat = np.zeros((8, n), dtype=np.float64)
    for d in range(8):
        run_policy(env, FixedHeadingStraightPolicy(d), seeds)
        t0_succ_mat[d] = env.success.cpu().numpy()
        t0_time_mat[d] = env.flight_time_s.cpu().numpy()
    t0_best_succ, t0_best_time = best_of_8(t0_succ_mat, t0_time_mat)
    print(f"  [3/3 Oracle-t0]    done em {time.time() - t2:.1f}s | Oracle(t0)={t0_best_succ.mean()*100:.1f}%", flush=True)
    del env

    def med(t_arr, s_arr):
        vals = t_arr[s_arr]
        return float(np.median(vals)) if len(vals) > 0 else float("nan")

    st_s = float(straight_succ.mean() * 100)
    nu_s = float(null_best_succ.mean() * 100)
    sw_s = float(sw_best_succ.mean() * 100)
    t0_s = float(t0_best_succ.mean() * 100)

    st_t = med(straight_time, straight_succ)
    nu_t = med(null_best_time, null_best_succ)
    sw_t = med(sw_best_time, sw_best_succ)
    t0_t = med(t0_best_time, t0_best_succ)

    delta_s = sw_s - nu_s  # p.p.
    delta_t = ((nu_t - sw_t) / nu_t * 100.0) if (nu_t > 0 and not np.isnan(sw_t)) else float("nan")

    res = {
        "scenario": name,
        "straight_succ_pct": round(st_s, 2),
        "null_best8_succ_pct": round(nu_s, 2),
        "oracle_switch_succ_pct": round(sw_s, 2),
        "oracle_t0_succ_pct": round(t0_s, 2),
        "delta_s_pp": round(delta_s, 2),
        "straight_med_time_s": round(st_t, 1),
        "null_best8_med_time_s": round(nu_t, 1),
        "oracle_switch_med_time_s": round(sw_t, 1),
        "oracle_t0_med_time_s": round(t0_t, 1),
        "delta_t_pct": round(delta_t, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  Straight={st_s:5.1f}% | Null-8={nu_s:5.1f}% | Oracle(switch)={sw_s:5.1f}% | Oracle(t0)={t0_s:5.1f}% "
        f"|| Δ_s={delta_s:+5.2f} p.p. | Δ_t={delta_t:+5.1f}% ({res['elapsed_s']}s)",
        flush=True,
    )
    return res


def load_canoas_uav_tables(out_root: Path, device: str):
    """Carrega as tabelas de Canoas UAV real (cache do Drive já gerado pelo v4_p2_eval_canoas_uav.py)."""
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
    return tables_uav


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-root", type=Path, required=True, help="ex.: /content/drive/MyDrive/drone_v3")
    parser.add_argument("--results-dir", type=Path, required=True, help="pasta de saída")
    parser.add_argument("--n-episodes", type=int, default=1000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    seeds = [2024 + i for i in range(args.n_episodes)]
    rows = []

    # 1. Taquari S2 L3 (σ=12, in-domain)
    job_l3 = {
        "descriptor": "dinov2_vits14_ftA",
        "fold": "A",
        "feature": "ft",
        "calibration_file": "calibration_noise_12.json",
        "obs_noise_sigma": 12.0,
        "obs_noise_seed": 0,
    }
    t_l3, _ = load_site_tables(job_l3, args.out_root, "taquari", "S2", "test", args.device)
    rows.append(evaluate_scenario("taquari_S2_L3", t_l3, RealisticConfig(window_cells=128), seeds, args.device))
    del t_l3

    # 2 & 3. Porto Alegre Ilhas e Centro (P1, zero-shot)
    job_base = {"descriptor": "dinov2_vits14_ftA", "fold": "A", "feature": "ft"}
    t_poa, _ = load_site_tables(job_base, args.out_root, "poa", "P1", "test", args.device)
    for reg in ("ilhas", "centro"):
        t_reg = restrict_to_region(t_poa, "poa", reg)
        rows.append(evaluate_scenario(f"poa_{reg}_P1", t_reg, RealisticConfig(window_cells=128), seeds, args.device))
    del t_poa

    # 4. Canoas Satélite (C1, zero-shot)
    t_can, _ = load_site_tables(job_base, args.out_root, "canoas", "C1", "test", args.device)
    rows.append(evaluate_scenario("canoas_sat_C1", t_can, RealisticConfig(window_cells=128), seeds, args.device))
    del t_can

    # 5. Canoas UAV Real (CBPMESP, 40x40 = 1.0 km, zero-shot cross-view)
    t_uav = load_canoas_uav_tables(args.out_root, args.device)
    rows.append(evaluate_scenario("canoas_uav_C1", t_uav, RealisticConfig(window_cells=40, min_window_valid=0.70), seeds, args.device))
    del t_uav

    # Regra do Gate (§2.1 DECISIONS_NBRP.md)
    n_pass_s = sum(1 for r in rows if r["delta_s_pp"] >= 5.0)
    n_pass_t = sum(1 for r in rows if r["delta_t_pct"] >= 20.0)
    if n_pass_s >= 3:
        verdict = "PLANO_PRINCIPAL"
    elif n_pass_t >= 3:
        verdict = "PLANO_B_TEMPO"
    else:
        verdict = "CONFIRMACAO_STRAIGHT_DOMINA"

    df = pd.DataFrame(rows)
    df.to_csv(args.results_dir / "oracle_gate_summary.csv", index=False)
    out = {
        "protocol": {"tau": TAU, "top_m": TOP_M, "t0_steps": T0_STEPS, "n_episodes": args.n_episodes},
        "n_scenarios_delta_s_ge_5pp": n_pass_s,
        "n_scenarios_delta_t_ge_20pct": n_pass_t,
        "verdict": verdict,
        "scenarios": rows,
    }
    (args.results_dir / "oracle_gate_verdict.json").write_text(json.dumps(out, indent=2))

    print("\n================ ORACLE GATE SUMMARY (§2.1) ================")
    print(df[["scenario", "straight_succ_pct", "null_best8_succ_pct", "oracle_switch_succ_pct", "delta_s_pp", "delta_t_pct"]].to_string(index=False))
    print(f"\nCenários com Δ_s >= 5.0 p.p.: {n_pass_s}/5 | Cenários com Δ_t >= 20%: {n_pass_t}/5")
    print(f">>> VEREDITO DO GATE: {verdict} <<<")


if __name__ == "__main__":
    main()
