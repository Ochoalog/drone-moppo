"""Non-Revisiting Belief-Guided Ray Planner (NBRP) e suas 4 ablações (PROPOSTA_METODO_ICUAS2027.md v2,
DECISIONS_NBRP.md N3, N5, N6, N7, N15, N16, N18, N19).

Princípio:
  0. Fase inicial (crença difusa): voa exatamente como `StraightPolicy` (mesma semente) enquanto
     `massa(top-8 picos > 100 m) < τ (0.5)` e `t < T0 (8 passos)`.
  1. Memória relativa de cobertura 𝒱_t: registra deslocamentos relativos no referencial de odometria
     e penaliza raios que revisitem células já percorridas (`revisit(d)`).
  2. Macro-raios persistentes (H, K fixos em metros): avalia as 8 direções como raios retos de H passos
     com rebatimento independente na borda da janela a partir de cada hipótese c_i. Mantém o rumo d*
     por K passos (ou até bater na borda).
  3. Critério J(d):
     - Variante A (NBRP): divergência par-a-par entre as top-M hipóteses pesada pelo prior de mudança
       w(x) = 1 - (1 - ε)·m_x (ε = 0.2, N18) e validade do mapa.
     - Variante B: distintividade estrutural do mapa ponderada pela crença ao longo do raio.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from dal.v3.agents.baselines import StraightPolicy, _DIRECTION_INDEX
from dal.v3.envs.realistic_env import HORIZONTAL_DIRECTIONS, RealisticBatchedEnv

DIRS_ARRAY = np.array(HORIZONTAL_DIRECTIONS, dtype=np.int64)  # (8, 2)


@dataclass(frozen=True)
class NBRPConfig:
    """Hiperparâmetros do NBRP (N18 e N19 fixam tau, trigger_m, t0 e eps_prior a priori)."""

    horizon: int = 6          # H passos (6 * 50 m = 300 m)
    persist: int = 6          # K passos de persistência de rumo (K=1 na ablação AML-like)
    top_m: int = 8            # M picos concorrentes avaliados em J(d)
    gamma: float = 0.95       # desconto ao longo do raio k=1..H
    lambda_rev: float = 0.2   # peso da penalidade de revisita
    use_prior: bool = True    # N5/N18: aplica w(x) = 1 - (1 - eps_prior)*m_x
    variant: str = "A"        # "A" = pairwise divergence (NBRP), "B" = distinctiveness ray
    eps_prior: float = 0.2    # N18: piso do peso do prior (seco=1.0, alagado=0.2)
    tau: float = 0.5          # N19: limiar de massa no gatilho
    trigger_m: int = 8        # N19: M=8 no gatilho
    t0: int = 8               # N19: T0=8 passos (400 m)
    min_peak_sep: int = 4     # > 100 m na grade de 25 m


def extract_top_m_peaks(
    belief: torch.Tensor, m: int, min_sep: int = 4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Seleciona os top-M picos locais separados por > min_sep células (vetorizado na GPU/CPU).

    Retorna (pr, pc, weights) de shape (B, M), com weights normalizados (soma = 1 por episódio).
    """
    b_size, h, w = belief.shape
    dev = belief.device
    b_work = belief.clone()
    yy, xx = torch.meshgrid(
        torch.arange(h, device=dev),
        torch.arange(w, device=dev),
        indexing="ij",
    )
    r2 = float(min_sep * min_sep)
    pr_list, pc_list, w_list = [], [], []
    for _ in range(m):
        flat = b_work.view(b_size, -1)
        vals, idx = flat.max(dim=1)
        pr = idx // w
        pc = idx % w
        pr_list.append(pr)
        pc_list.append(pc)
        w_list.append(vals)
        near = ((yy.view(1, h, w) - pr.view(b_size, 1, 1)) ** 2 + (xx.view(1, h, w) - pc.view(b_size, 1, 1)) ** 2) <= r2
        b_work = b_work.masked_fill(near, 0.0)
    pr_t = torch.stack(pr_list, dim=1)  # (B, M)
    pc_t = torch.stack(pc_list, dim=1)  # (B, M)
    w_t = torch.stack(w_list, dim=1)    # (B, M)
    return pr_t, pc_t, w_t


def rollout_rays_per_hypothesis(
    pr: torch.Tensor,
    pc: torch.Tensor,
    win_size: int,
    step_cells: int,
    horizon: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Projeta raios retos de H passos nas 8 direções a partir de cada hipótese (pr, pc),
    com rebatimento independente na borda [0, win_size - 1] (N16).

    Retorna (ray_r, ray_c) de shape (B, 8, M, H).
    """
    b_size, m = pr.shape
    dev = pr.device
    dirs = torch.tensor(DIRS_ARRAY, dtype=torch.long, device=dev)  # (8, 2)
    cur_r = pr[:, None, :].expand(b_size, 8, m).clone()
    cur_c = pc[:, None, :].expand(b_size, 8, m).clone()
    dr = dirs[None, :, 0:1].expand(b_size, 8, m).clone()
    dc = dirs[None, :, 1:2].expand(b_size, 8, m).clone()

    out_r, out_c = [], []
    for _ in range(horizon):
        nxt_r = cur_r + dr * step_cells
        nxt_c = cur_c + dc * step_cells
        oob_r = (nxt_r < 0) | (nxt_r >= win_size)
        oob_c = (nxt_c < 0) | (nxt_c >= win_size)
        dr = torch.where(oob_r, -dr, dr)
        dc = torch.where(oob_c, -dc, dc)
        cur_r = (cur_r + dr * step_cells).clamp(0, win_size - 1)
        cur_c = (cur_c + dc * step_cells).clamp(0, win_size - 1)
        out_r.append(cur_r)
        out_c.append(cur_c)
    return torch.stack(out_r, dim=-1), torch.stack(out_c, dim=-1)


class NBRPPolicy(StraightPolicy):
    """Non-Revisiting Belief-Guided Ray Planner (NBRP) em lote para RealisticBatchedEnv."""

    def __init__(self, cfg: NBRPConfig | None = None, name: str = "nbrp"):
        self.cfg = cfg or NBRPConfig()
        self.name = name

    def reset(self, env: RealisticBatchedEnv, seeds: list[int]) -> None:
        super().reset(env, seeds)
        n = len(seeds)
        dev = env.device
        self.step_cells = max(1, int(round(env.cfg.step_m / env.cfg.cell_m)))
        self.switched = np.zeros(n, dtype=bool)
        self.steps_left = np.zeros(n, dtype=np.int64)
        # Memória relativa de cobertura 𝒱_t: histórico de (rel_r, rel_c) em células (N, max_steps+1, 2)
        self.rel_pos = torch.zeros((n, 2), dtype=torch.int16, device=dev)
        self.rel_hist = torch.zeros((n, env.cfg.max_steps + 2, 2), dtype=torch.int16, device=dev)
        self.hist_len = 1  # t=0 -> (0, 0) já visitado

        # Cache opcional do canal de distintividade (Variante B; chave "distinct" em pipeline.py)
        dist_np = env.tables.extra_channels.get("distinct")
        if dist_np is None:
            dist_np = env.tables.extra_channels.get("distinctiveness")
        self._distinct = (
            None if dist_np is None else torch.as_tensor(dist_np, dtype=torch.float32, device=dev).reshape(-1)
        )
        self._dirs_t = torch.tensor(DIRS_ARRAY, dtype=torch.int16, device=dev)

    def _compute_revisit(self, idx_t: torch.Tensor) -> torch.Tensor:
        """revisit(d): número de células de 𝒱_t atravessadas pelo raio d nos próximos H passos (N16)."""
        b_size = idx_t.numel()
        h = self.cfg.horizon
        dev = idx_t.device
        # Posições relativas futuras ao longo dos 8 raios: (B, 8, H, 2)
        ks = torch.arange(1, h + 1, dtype=torch.int16, device=dev).view(1, 1, h, 1) * self.step_cells
        cand = self.rel_pos[idx_t].view(b_size, 1, 1, 2) + self._dirs_t.view(1, 8, 1, 2) * ks  # (B, 8, H, 2)
        hist = self.rel_hist[idx_t, : self.hist_len]  # (B, T, 2)
        # Considera revisitada se cair dentro de <= 1 célula (25 m) de uma posição já visitada
        diff = (cand.unsqueeze(3) - hist.view(b_size, 1, 1, self.hist_len, 2)).abs().amax(dim=-1)  # (B, 8, H, T)
        hit = (diff <= 1).any(dim=-1)  # (B, 8, H)
        return hit.float().sum(dim=-1)  # (B, 8)

    def _select_best_heading(self, env: RealisticBatchedEnv, idx_np: np.ndarray) -> np.ndarray:
        """Avalia J(d) nas 8 direções para os episódios em `idx_np` e retorna os índices de direção (0..7)."""
        cfg = self.cfg
        dev = env.device
        idx_t = torch.as_tensor(idx_np, dtype=torch.long, device=dev)
        b_size = idx_t.numel()
        W = env.W

        pr, pc, raw_w = extract_top_m_peaks(env.belief[idx_t], m=cfg.top_m, min_sep=cfg.min_peak_sep)
        weights = raw_w / raw_w.sum(dim=1, keepdim=True).clamp(min=1e-12)  # (B, M)

        ray_r, ray_c = rollout_rays_per_hypothesis(pr, pc, W, self.step_cells, cfg.horizon)  # (B, 8, M, H)
        local_flat = ray_r * W + ray_c  # (B, 8, M, H)
        win_cells = env.window_cells[idx_t]  # (B, W*W)
        global_cells = win_cells.gather(1, local_flat.view(b_size, -1)).view(b_size, 8, cfg.top_m, cfg.horizon)

        # Validade no mapa pré-evento: (B, 8, M, H)
        win_ok_flat = env.win_map_ok[idx_t].view(b_size, -1)
        ok = win_ok_flat.gather(1, local_flat.view(b_size, -1)).view(b_size, 8, cfg.top_m, cfg.horizon).float()

        # Peso do prior de mudança (N18): w(x) = 1 - (1 - eps)*m_x
        if cfg.use_prior and env.prior is not None:
            m_val = env.prior[global_cells].float()
            w_prior = 1.0 - (1.0 - cfg.eps_prior) * m_val
        else:
            w_prior = torch.ones_like(ok)

        eff_ok = ok * w_prior  # (B, 8, M, H)
        gammas = (cfg.gamma ** torch.arange(cfg.horizon, dtype=torch.float32, device=dev)).view(1, 1, cfg.horizon)

        if cfg.variant == "A":
            # Descritores do mapa na altitude atual (100 m por padrão; N9)
            alt = int(env.cfg.altitudes_m[int(env.altitude_index[idx_t[0]].item())])
            z = env.map_desc[alt][global_cells]  # (B, 8, M, H, D)
            # Similaridade par-a-par z_i^T z_j por (B, 8, H): permute para (B, 8, H, M, D)
            z_perm = z.permute(0, 1, 3, 2, 4)
            sim = torch.matmul(z_perm, z_perm.transpose(-1, -2))  # (B, 8, H, M, M)
            div = (1.0 - sim).clamp(min=0.0)
            ew = eff_ok.permute(0, 1, 3, 2)  # (B, 8, H, M)
            bw = weights.view(b_size, 1, 1, cfg.top_m)  # (B, 1, 1, M)
            wb = bw * ew  # (B, 8, H, M)
            # Soma sobre i < j = 0.5 * (soma sobre todos i, j - diagonal); diagonal de div é ~0
            tri_mask = torch.triu(torch.ones((cfg.top_m, cfg.top_m), device=dev), diagonal=1).view(1, 1, 1, cfg.top_m, cfg.top_m)
            pair_w = wb.unsqueeze(-1) * wb.unsqueeze(-2) * tri_mask
            step_score = (pair_w * div).sum(dim=(-1, -2))  # (B, 8, H)
            score = (step_score * gammas).sum(dim=-1)  # (B, 8)
        elif cfg.variant == "B":
            if self._distinct is None:
                raise ValueError("Variante B exige canal 'distinctiveness' em tables.extra_channels")
            dist_v = self._distinct[global_cells]  # (B, 8, M, H)
            bw = weights.view(b_size, 1, cfg.top_m, 1)
            step_score = (bw * dist_v * eff_ok).sum(dim=2)  # (B, 8, H)
            score = (step_score * gammas).sum(dim=-1)  # (B, 8)
        else:
            raise ValueError(f"Variante desconhecida: {cfg.variant}")

        if cfg.lambda_rev > 0.0:
            rev = self._compute_revisit(idx_t)  # (B, 8)
            score = score - cfg.lambda_rev * rev

        return score.argmax(dim=1).cpu().numpy()

    def act(self, env: RealisticBatchedEnv) -> torch.Tensor:
        cfg = self.cfg
        active = ~env.done.cpu().numpy()
        blocked = env.blocked_axes.cpu().numpy()
        hit_border = blocked.any(axis=1)

        # 1. Verifica gatilho da fase inicial (N19: massa(top-8) >= 0.5 ou t >= 8)
        not_yet = active & (~self.switched)
        just_switched = np.zeros(len(active), dtype=bool)
        if not_yet.any():
            t_cur = env.t.cpu().numpy()
            idx_ny = np.nonzero(not_yet)[0]
            _, _, vals_ny = extract_top_m_peaks(env.belief[idx_ny], m=cfg.trigger_m, min_sep=cfg.min_peak_sep)
            mass_ny = vals_ny.sum(dim=1).cpu().numpy()
            trig = (mass_ny >= cfg.tau) | (t_cur[idx_ny] >= cfg.t0)
            if trig.any():
                hit = idx_ny[trig]
                self.switched[hit] = True
                just_switched[hit] = True

        # 2. Episódios que precisam replanejar agora: recém-trocados, ou persistência zerou, ou bateram na borda
        need_replan = active & self.switched & (just_switched | (self.steps_left <= 0) | hit_border)
        if need_replan.any():
            idx_rp = np.nonzero(need_replan)[0]
            best_dirs = self._select_best_heading(env, idx_rp)
            self.direction[idx_rp] = DIRS_ARRAY[best_dirs]
            self.steps_left[idx_rp] = cfg.persist

        # 3. Para quem ainda está na fase inicial (Straight) ou colidiu na borda: aplica rebatimento padrão
        still_straight = active & (~self.switched)
        if still_straight.any():
            self.direction[still_straight] = np.where(
                blocked[still_straight], -self.direction[still_straight], self.direction[still_straight]
            )
        # Se um replanejamento escolheu uma direção bloqueada na borda, rebate também para não ficar preso
        self.direction = np.where(blocked, -self.direction, self.direction)

        # Decrementa persistência e atualiza memória relativa de cobertura 𝒱_t
        self.steps_left = np.maximum(0, self.steps_left - 1)
        actions = torch.tensor([_DIRECTION_INDEX[tuple(d)] for d in self.direction], dtype=torch.long)

        # Atualiza posição relativa estimada (referencial de odometria, sem GPS)
        step_delta = torch.as_tensor(self.direction * self.step_cells, dtype=torch.int16, device=env.device)
        active_t = torch.as_tensor(active, dtype=torch.bool, device=env.device).unsqueeze(1)
        self.rel_pos = torch.where(active_t, self.rel_pos + step_delta, self.rel_pos)
        if self.hist_len < self.rel_hist.shape[1]:
            self.rel_hist[:, self.hist_len] = self.rel_pos
            self.hist_len += 1

        return actions


def make_nbrp_ablations(base: NBRPConfig) -> dict[str, NBRPPolicy]:
    """Cria o NBRP principal + as 4 ablações pré-especificadas em DECISIONS_NBRP.md (N6)."""
    return {
        "nbrp": NBRPPolicy(base, name="nbrp"),
        "nbrp_no_prior": NBRPPolicy(
            NBRPConfig(**{**base.__dict__, "use_prior": False}), name="nbrp_no_prior"
        ),
        "nbrp_var_b": NBRPPolicy(
            NBRPConfig(**{**base.__dict__, "variant": "B"}), name="nbrp_var_b"
        ),
        "nbrp_no_mem": NBRPPolicy(
            NBRPConfig(**{**base.__dict__, "lambda_rev": 0.0}), name="nbrp_no_mem"
        ),
        "aml_unconstrained": NBRPPolicy(
            NBRPConfig(**{**base.__dict__, "persist": 1, "lambda_rev": 0.0, "use_prior": False}),
            name="aml_unconstrained",
        ),
    }
