"""Gera Fig. 4 (qualitativa pareada, Taquari S2 Episódio 2): PPO localiza em 24 passos enquanto
a linha reta falha por timeout (80 passos), com sequência de evolução da crença de ambos.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.gridspec import GridSpec
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dal.config import load_config
from dal.grid import Grid

TRAJ_DIR = ROOT.parent / "drone_active_loc" / "results" / "traj"
SAT_TIF = ROOT / "data_v3" / "raw" / "taquari_pre_oct23_0.610m.tif"
OUT_PDF = ROOT / "paper" / "figures" / "fig4_qualitative_s2.pdf"
OUT_PNG = ROOT / "paper" / "figures" / "fig4_qualitative_s2.png"


def load_window_rgb(r0: int, c0: int, w_cells: int = 64, cell_m: float = 50.0) -> np.ndarray:
    cfg = load_config("configs/default.yaml")
    grid = Grid.from_aoi(**cfg["data"]["aoi"], cell=cell_m)
    x_min = grid.x0 + c0 * cell_m
    x_max = x_min + w_cells * cell_m
    y_max = grid.y1 - r0 * cell_m
    y_min = y_max - w_cells * cell_m
    with rasterio.open(SAT_TIF) as ds:
        win = from_bounds(x_min, y_min, x_max, y_max, ds.transform)
        arr = ds.read([1, 2, 3], window=win, out_shape=(3, 512, 512))
    return np.transpose(arr, (1, 2, 0))


def plot_belief(ax, belief: np.ndarray, true_rc: np.ndarray, title: str) -> None:
    b = np.log10(np.maximum(belief, 1e-6))
    ax.imshow(b, cmap="magma", vmin=-5.5, vmax=0.0, interpolation="nearest")
    ax.scatter([true_rc[1]], [true_rc[0]], s=36, facecolors="none", edgecolors="#00ffcc", linewidths=1.3)
    ax.set_title(title, fontsize=7.5, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    ppo = np.load(TRAJ_DIR / "test_S2_ppo0_ep2.npz")
    st = np.load(TRAJ_DIR / "test_S2_straight_ep2.npz")
    r0, c0 = int(ppo["window"][0]), int(ppo["window"][1])
    bg = load_window_rgb(r0, c0, w_cells=64, cell_m=50.0)

    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig = plt.figure(figsize=(7.1, 2.55), dpi=200)
    gs = GridSpec(2, 5, width_ratios=[2.2, 0.12, 1.0, 1.0, 1.0], wspace=0.08, hspace=0.28)

    # (a) Mapa pré-evento + trajetórias pareadas (PPO sucesso vs Straight timeout)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_map.imshow(bg, extent=(0, 64, 64, 0), interpolation="lanczos")
    p_tr = ppo["traj"]
    s_tr = st["traj"]
    ax_map.plot(s_tr[:, 1] + 0.5, s_tr[:, 0] + 0.5, color="#ff4d4d", lw=1.3, alpha=0.9, label="Straight (timeout, 80 steps)")
    ax_map.plot(p_tr[:, 1] + 0.5, p_tr[:, 0] + 0.5, color="#00e676", lw=1.8, label="PPO (success, 24 steps)")
    ax_map.scatter([p_tr[0, 1] + 0.5], [p_tr[0, 0] + 0.5], s=55, marker="*", color="yellow", edgecolors="black", lw=0.6, zorder=5, label="Start")
    ax_map.scatter([p_tr[-1, 1] + 0.5], [p_tr[-1, 0] + 0.5], s=35, marker="o", color="#00e676", edgecolors="black", lw=0.7, zorder=5)
    ax_map.scatter([s_tr[-1, 1] + 0.5], [s_tr[-1, 0] + 0.5], s=35, marker="x", color="#ff4d4d", lw=1.4, zorder=5)
    ax_map.set_title("(a) Paired trajectories (Taquari S2, 3.2×3.2 km)", fontsize=8, pad=3)
    ax_map.legend(loc="lower left", fontsize=6.3, framealpha=0.82, handlelength=1.4, borderpad=0.3)
    ax_map.set_xticks([])
    ax_map.set_yticks([])

    # (b) Sequência de crença PPO (t=1, t=12, t=24)
    for col, (t, lbl) in enumerate([(0, "PPO t=1"), (11, "PPO t=12"), (len(p_tr) - 1, "PPO t=24 (succ.)")]):
        ax = fig.add_subplot(gs[0, col + 2])
        plot_belief(ax, ppo["beliefs"][t], p_tr[t], lbl)
        if col == 0:
            ax.set_ylabel("PPO", fontsize=7.5, fontweight="bold", color="#008040")

    # (c) Sequência de crença Straight (t=24, t=50, t=80)
    for col, (t, lbl) in enumerate([(23, "Straight t=24"), (49, "Straight t=50"), (len(s_tr) - 1, "Straight t=80 (timeout)")]):
        ax = fig.add_subplot(gs[1, col + 2])
        plot_belief(ax, st["beliefs"][t], s_tr[t], lbl)
        if col == 0:
            ax.set_ylabel("Straight", fontsize=7.5, fontweight="bold", color="#cc2222")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.03)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
