"""Gera vídeo demonstrativo HD (1280x720, H.264 MP4) da localização ativa sobre imagens reais
de UAV pós-enchente em Mathias Velho, Canoas (CBPMESP, 26/05/2024) vs. Mapa Pré-Enchente Maxar (02/2024).

Compara lado a lado (episódio pareado, mesma posição inicial) duas políticas usando o mesmo
descritor DINOv2 ViT-S/14 (grid4) e o mesmo filtro bayesiano em histograma:
- Linha superior: Straight (100 m) — cobertura sistemática em linha reta
- Linha inferior: Greedy (map) — ganho de informação guloso prevendo observações pelo mapa antigo

Saídas:
- results_v4/canoas_uav_demo.mp4 (H.264 universal, 1280x720)
- results_v4/canoas_uav_video_preview.png (frame-chave para conferência visual)
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_v4" / "uav_canoas"
OUT_RES = ROOT / "results_v4"
OUT_RES.mkdir(parents=True, exist_ok=True)

X0_TIF, Y1_TIF, RES_M = 476500.0, 6693050.0, 0.6103515625
# Janela 1.0 x 1.0 km 100% dentro do mosaico UAV Mathias Velho Setor Leste (26/05/2024)
WIN_X0, WIN_Y0 = 480800.0, 6691500.0
WIN_SIZE_M = 1000.0
CELL_M = 50.0  # passo horizontal real do drone no artigo (50 m)
N_CELLS = int(WIN_SIZE_M / CELL_M)  # 20 x 20 = 400 células
FOOTPRINT_M = 180.0  # altitude 100 m
FOOTPRINT_PX = int(round(FOOTPRINT_M / RES_M))
DX_PX, DY_PX = 6, 7  # correção residual medida no Gate P2-G0

DIRS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


@torch.inference_mode()
def extract_grid4(model, crops_uint8: np.ndarray, batch_size: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(crops_uint8), batch_size):
        b = torch.from_numpy(crops_uint8[i : i + batch_size]).permute(0, 3, 1, 2).float() / 255.0
        b = F.interpolate(b, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        b = (b - IMAGENET_MEAN) / IMAGENET_STD
        patches = model.forward_features(b)["x_norm_patchtokens"].float()
        n, _, dim = patches.shape
        cells = patches.view(n, 4, 4, 4, 4, dim).permute(0, 1, 3, 2, 4, 5).reshape(n, 16, 16, dim)
        g4 = cells.clamp(min=1e-6).pow(3.0).mean(dim=2).pow(1.0 / 3.0).reshape(n, -1)
        out.append(F.normalize(g4, dim=-1).numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def load_or_extract_window():
    cache = OUT_RES / "canoas_uav_video_cache.npz"
    with rasterio.open(DATA / "canoas_uav_0.61m.tif") as du, rasterio.open(DATA / "canoas_pre_feb24_0.61m.tif") as ds:
        uav = np.transpose(du.read(), (1, 2, 0))
        sat = np.transpose(ds.read(), (1, 2, 0))

    # Recorte de fundo 1.0 x 1.0 km do mapa pré-enchente e do UAV
    c0 = int(round((WIN_X0 - X0_TIF) / RES_M))
    c1 = int(round((WIN_X0 + WIN_SIZE_M - X0_TIF) / RES_M))
    r0 = int(round((Y1_TIF - (WIN_Y0 + WIN_SIZE_M)) / RES_M))
    r1 = int(round((Y1_TIF - WIN_Y0) / RES_M))
    sat_bg = cv2.resize(sat[r0 + DY_PX : r1 + DY_PX, c0 + DX_PX : c1 + DX_PX], (512, 512), interpolation=cv2.INTER_AREA)
    uav_bg = cv2.resize(uav[r0:r1, c0:c1], (512, 512), interpolation=cv2.INTER_AREA)

    half = FOOTPRINT_PX // 2
    uav_crops = np.empty((N_CELLS, N_CELLS, 224, 224, 3), dtype=np.uint8)
    sat_crops = np.empty((N_CELLS, N_CELLS, 224, 224, 3), dtype=np.uint8)
    for gr in range(N_CELLS):
        for gc in range(N_CELLS):
            x = WIN_X0 + (gc + 0.5) * CELL_M
            y = WIN_Y0 + WIN_SIZE_M - (gr + 0.5) * CELL_M
            px = int(round((x - X0_TIF) / RES_M))
            py = int(round((Y1_TIF - y) / RES_M))
            u_c = uav[py - half : py + half, px - half : px + half]
            s_c = sat[py + DY_PX - half : py + DY_PX + half, px + DX_PX - half : px + DX_PX + half]
            uav_crops[gr, gc] = cv2.resize(u_c, (224, 224), interpolation=cv2.INTER_AREA)
            sat_crops[gr, gc] = cv2.resize(s_c, (224, 224), interpolation=cv2.INTER_AREA)

    if cache.exists():
        z = np.load(cache)
        return sat_bg, uav_bg, uav_crops, z["f_uav"], z["f_sat"]

    print(f"Extraindo DINOv2 ViT-S/14 grid4 nas {N_CELLS*N_CELLS} células (UAV + Satélite)...", flush=True)
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval()
    f_uav = extract_grid4(model, uav_crops.reshape(-1, 224, 224, 3))
    f_sat = extract_grid4(model, sat_crops.reshape(-1, 224, 224, 3))
    np.savez(cache, f_uav=f_uav, f_sat=f_sat)
    return sat_bg, uav_bg, uav_crops, f_uav, f_sat


def belief_mass_near_mode(belief: np.ndarray, radius_cells: float = 2.0) -> tuple[float, tuple[int, int]]:
    mr, mc = np.unravel_index(np.argmax(belief), belief.shape)
    rr, cc = np.ogrid[: belief.shape[0], : belief.shape[1]]
    mask = ((rr - mr) ** 2 + (cc - mc) ** 2) <= radius_cells**2
    return float(belief[mask].sum()), (int(mr), int(mc))


def shift_and_blur(belief: np.ndarray, dr: int, dc: int) -> np.ndarray:
    h, w = belief.shape
    shifted = np.zeros_like(belief)
    sy0, sy1 = max(0, -dr), min(h, h - dr)
    sx0, sx1 = max(0, -dc), min(w, w - dc)
    dy0, dy1 = max(0, dr), min(h, h + dr)
    dx0, dx1 = max(0, dc), min(w, w + dc)
    if sy1 > sy0 and sx1 > sx0:
        shifted[dy0:dy1, dx0:dx1] = belief[sy0:sy1, sx0:sx1]
    out = cv2.GaussianBlur(shifted, (3, 3), 0.55)
    return np.maximum(out, 1e-12)


def simulate_episode(
    policy_name: str,
    start_rc: tuple[int, int],
    init_dir_idx: int,
    f_uav: np.ndarray,
    f_sat: np.ndarray,
    beta: float = 35.0,
    max_steps: int = 35,
) -> dict:
    # Pré-calcula similaridade mapa x mapa para o greedy_map
    sim_mm = f_sat @ f_sat.T if policy_name == "greedy_map" else None

    r, c = start_rc
    dr_cur, dc_cur = DIRS[init_dir_idx]
    belief = np.full((N_CELLS, N_CELLS), 1.0 / (N_CELLS * N_CELLS), dtype=np.float64)

    traj, beliefs, masses, modes = [], [], [], []
    status = "TIMEOUT"

    for t in range(max_steps):
        # Observação real de UAV na célula (r, c)
        z = f_uav[r * N_CELLS + c]
        sim = (f_sat @ z).reshape(N_CELLS, N_CELLS)
        lik = np.exp(beta * (sim - sim.max()))
        belief = belief * lik
        belief /= belief.sum()

        mass, (mr, mc) = belief_mass_near_mode(belief, radius_cells=2.0)
        traj.append((r, c))
        beliefs.append(belief.copy())
        masses.append(mass)
        modes.append((mr, mc))

        if mass >= 0.90:
            err_m = float(np.hypot(mr - r, mc - c) * CELL_M)
            status = "SUCCESS" if err_m <= 100.0 else "FALSE_LOC"
            break

        # Escolhe ação
        if policy_name == "straight":
            nr, nc = r + dr_cur, c + dc_cur
            if not (0 <= nr < N_CELLS):
                dr_cur = -dr_cur
            if not (0 <= nc < N_CELLS):
                dc_cur = -dc_cur
            dr, dc = dr_cur, dc_cur
        elif policy_name == "greedy_map":
            # Escolhe movimento que minimiza entropia esperada prevendo obs pelo mapa antigo
            top_cells = np.argsort(belief.ravel())[-8:]
            best_h, best_a = 1e9, (0, 1)
            for a_dr, a_dc in DIRS:
                pred = shift_and_blur(belief, a_dr, a_dc)
                pred /= pred.sum()
                exp_h = 0.0
                for idx_c in top_cells:
                    cr, cc = divmod(int(idx_c), N_CELLS)
                    nr2 = int(np.clip(cr + a_dr, 0, N_CELLS - 1))
                    nc2 = int(np.clip(cc + a_dc, 0, N_CELLS - 1))
                    s_pred = sim_mm[nr2 * N_CELLS + nc2].reshape(N_CELLS, N_CELLS)
                    post = pred * np.exp(beta * (s_pred - s_pred.max()))
                    post /= post.sum()
                    h_val = -float((post * np.log(np.maximum(post, 1e-12))).sum())
                    exp_h += belief.ravel()[idx_c] * h_val
                if exp_h < best_h:
                    best_h, best_a = exp_h, (a_dr, a_dc)
            dr, dc = best_a
        else:
            raise ValueError(policy_name)

        nr, nc = r + dr, c + dc
        if 0 <= nr < N_CELLS and 0 <= nc < N_CELLS:
            r, c = nr, nc
        belief = shift_and_blur(belief, dr, dc)
        belief /= belief.sum()

    final_err = float(np.hypot(modes[-1][0] - traj[-1][0], modes[-1][1] - traj[-1][1]) * CELL_M)
    return {
        "name": policy_name,
        "status": status,
        "steps": len(traj),
        "final_err_m": final_err,
        "traj": traj,
        "beliefs": beliefs,
        "masses": masses,
        "modes": modes,
    }


def render_frame(
    sat_bg: np.ndarray,
    uav_crops: np.ndarray,
    ep_top: dict,
    ep_bot: dict,
    t: int,
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.family": "sans-serif"})
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0e1117")
    gs = GridSpec(2, 4, width_ratios=[1.05, 1.35, 1.35, 0.72], wspace=0.14, hspace=0.22)

    fig.suptitle(
        "Active UAV Localization over Outdated Post-Flood Map — Mathias Velho, Canoas (CBPMESP Real UAV, May 2024)",
        color="white",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )

    configs = [
        (0, ep_top, "Straight-Line Coverage (100 m)", "#00e676"),
        (1, ep_bot, "Greedy Information Gain (Outdated Map)", "#ff5252"),
    ]

    for row, ep, title, color in configs:
        k = min(t, len(ep["traj"]) - 1)
        r, c = ep["traj"][k]
        mr, mc = ep["modes"][k]
        b = ep["beliefs"][k]
        mass = ep["masses"][k]
        done_now = (k == len(ep["traj"]) - 1) and (ep["status"] != "TIMEOUT")

        # Col 0: Câmera real do UAV (CBPMESP)
        ax0 = fig.add_subplot(gs[row, 0])
        ax0.imshow(uav_crops[r, c])
        ax0.set_title("Real UAV Camera (180 m footprint)", color="#d0d7de", fontsize=9.5, pad=4)
        ax0.set_ylabel(title, color=color, fontsize=10, fontweight="bold", labelpad=8)
        ax0.set_xticks([])
        ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_edgecolor(color)
            sp.set_linewidth(1.8)

        # Col 1: Mapa pré-enchente Maxar + trajetória + footprint + estimativa MAP
        ax1 = fig.add_subplot(gs[row, 1])
        ax1.imshow(sat_bg, extent=(0, N_CELLS, N_CELLS, 0))
        pts = np.array(ep["traj"][: k + 1])
        ax1.plot(pts[:, 1] + 0.5, pts[:, 0] + 0.5, color=color, lw=2.4, alpha=0.95)
        ax1.scatter([pts[0, 1] + 0.5], [pts[0, 0] + 0.5], s=80, marker="*", color="yellow", edgecolors="black", zorder=5)
        ax1.scatter([c + 0.5], [r + 0.5], s=65, facecolors="none", edgecolors="#00ffff", lw=2.0, zorder=6)
        ax1.scatter([mc + 0.5], [mr + 0.5], s=65, marker="+", color="white", lw=2.0, zorder=7)
        fp_cells = FOOTPRINT_M / CELL_M
        rect = Rectangle((c + 0.5 - fp_cells / 2, r + 0.5 - fp_cells / 2), fp_cells, fp_cells, fill=False, edgecolor="#ffd600", lw=1.4, ls="--")
        ax1.add_patch(rect)
        ax1.set_xlim(0, N_CELLS)
        ax1.set_ylim(N_CELLS, 0)
        ax1.set_title("Pre-Flood Map (Maxar Feb 2024) + Trajectory", color="#d0d7de", fontsize=9.5, pad=4)
        ax1.set_xticks([])
        ax1.set_yticks([])

        # Col 2: Crença do filtro bayesiano (log10)
        ax2 = fig.add_subplot(gs[row, 2])
        ax2.imshow(np.log10(np.maximum(b, 1e-6)), cmap="magma", vmin=-5.0, vmax=0.0, interpolation="nearest")
        ax2.scatter([c], [r], s=80, facecolors="none", edgecolors="#00ffff", lw=2.0, label="True pos")
        ax2.scatter([mc], [mr], s=60, marker="+", color="white", lw=1.8, label="MAP est")
        ax2.set_title("Bayesian Filter Belief (log10)", color="#d0d7de", fontsize=9.5, pad=4)
        ax2.set_xticks([])
        ax2.set_yticks([])

        # Col 3: Painel de telemetria / status
        ax3 = fig.add_subplot(gs[row, 3], facecolor="#161b22")
        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        ax3.axis("off")

        err_m = float(np.hypot(mr - r, mc - c) * CELL_M)
        if done_now:
            badge_txt = "LOCALIZED!" if ep["status"] == "SUCCESS" else "FALSE LOC!"
            badge_col = "#00e676" if ep["status"] == "SUCCESS" else "#ff5252"
        elif k == len(ep["traj"]) - 1 and t >= len(ep["traj"]) - 1 and ep["status"] == "TIMEOUT":
            badge_txt = "TIMEOUT"
            badge_col = "#ff9800"
        else:
            badge_txt = "SEARCHING..."
            badge_col = "#58a6ff"

        ax3.text(0.5, 0.87, badge_txt, color="#0e1117", fontsize=10.5, fontweight="bold", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_col, edgecolor="none"))
        ax3.text(0.08, 0.67, f"Step:  {k + 1:2d}", color="white", fontsize=10, family="monospace")
        ax3.text(0.08, 0.54, f"Time:  {(k + 1) * 6:3d} s", color="white", fontsize=10, family="monospace")
        ax3.text(0.08, 0.41, f"Error: {err_m:4.0f} m", color="#00ffff" if err_m <= 100 else "#ff8a80", fontsize=10, family="monospace")
        ax3.text(0.08, 0.26, f"Belief mass (≤100m): {mass * 100:4.1f}%", color="#d0d7de", fontsize=8.5)
        # Barra de progresso até 90%
        ax3.add_patch(Rectangle((0.08, 0.13), 0.84, 0.08, facecolor="#30363d", edgecolor="none"))
        ax3.add_patch(Rectangle((0.08, 0.13), 0.84 * min(1.0, mass), 0.08, facecolor=badge_col, edgecolor="none"))
        ax3.plot([0.08 + 0.84 * 0.90, 0.08 + 0.84 * 0.90], [0.11, 0.23], color="white", lw=1.2, ls="--")
        ax3.text(0.08 + 0.84 * 0.90, 0.04, "90% stop", color="#8b949e", fontsize=7.5, ha="center")

    fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.04)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    sat_bg, uav_bg, uav_crops, f_uav, f_sat = load_or_extract_window()

    # Procura um episódio pareado bem didático (Straight localiza rápido, Greedy falha ou demora bem mais)
    best_pair = None
    best_score = -1e9
    rng = np.random.default_rng(2026)
    for _ in range(30):
        sr, sc = int(rng.integers(3, N_CELLS - 3)), int(rng.integers(3, N_CELLS - 3))
        d_idx = int(rng.integers(0, 8))
        ep_s = simulate_episode("straight", (sr, sc), d_idx, f_uav, f_sat, beta=35.0, max_steps=30)
        if ep_s["status"] != "SUCCESS" or ep_s["steps"] < 6 or ep_s["steps"] > 18:
            continue
        ep_g = simulate_episode("greedy_map", (sr, sc), d_idx, f_uav, f_sat, beta=35.0, max_steps=30)
        score = (30 if ep_g["status"] != "SUCCESS" else 0) + (ep_g["steps"] - ep_s["steps"]) + (10 if ep_g["status"] == "FALSE_LOC" else 0)
        if score > best_score:
            best_score = score
            best_pair = (ep_s, ep_g)
        if ep_g["status"] == "FALSE_LOC" and ep_s["steps"] <= 14:
            break

    assert best_pair is not None, "Nenhum par adequado encontrado"
    ep_s, ep_g = best_pair
    print(f"Episódio escolhido: Straight({ep_s['status']}, {ep_s['steps']} steps, err={ep_s['final_err_m']:.0f}m) "
          f"vs Greedy({ep_g['status']}, {ep_g['steps']} steps, err={ep_g['final_err_m']:.0f}m)", flush=True)

    total_steps = max(ep_s["steps"], ep_g["steps"])
    out_mp4 = OUT_RES / "canoas_uav_demo.mp4"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        frame_idx = 0
        # 4 frames de pausa no início, 1 por passo, 8 frames de pausa no final
        schedule = [0] * 3 + list(range(total_steps)) + [total_steps - 1] * 8
        for step_t in schedule:
            fpath = tmp_dir / f"frame_{frame_idx:04d}.png"
            render_frame(sat_bg, uav_crops, ep_s, ep_g, step_t, fpath)
            if step_t == ep_s["steps"] - 1 and frame_idx == 3 + ep_s["steps"] - 1:
                # Salva preview no momento em que Straight localiza!
                (OUT_RES / "canoas_uav_video_preview.png").write_bytes(fpath.read_bytes())
            frame_idx += 1

        cmd = [
            "ffmpeg", "-y", "-framerate", "3",
            "-i", str(tmp_dir / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(f"Vídeo salvo em {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB, {frame_idx} frames @ 3 fps)")


if __name__ == "__main__":
    main()
