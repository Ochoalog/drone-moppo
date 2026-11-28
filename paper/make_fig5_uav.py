"""Gera Fig. 5 (Validação Real UAV em Canoas / Mathias Velho — CBPMESP maio/2024):
(a) Mapa pré-enchente Maxar (02/2024) com contorno dos 5,17 km² cobertos pelo UAV;
(b) Zoom 600 m comparando Satélite Pré-Enchente vs. Ortomosaico Real UAV Pós-Enchente (ruas alagadas/lama);
(c) Taxa de sucesso pareada com IC 95% hierárquico (64 janelas de 1,0×1,0 km, 1.000 episódios).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[1]
UAV_TIF = ROOT / "data_v4" / "uav_canoas" / "canoas_uav_0.61m.tif"
SAT_TIF = ROOT / "data_v4" / "uav_canoas" / "canoas_pre_feb24_0.61m.tif"
STATS_JSON = ROOT / "results_v4" / "canoas_uav_stats.json"
OUT_PDF = ROOT / "paper" / "figures" / "fig5_uav_canoas.pdf"
OUT_PNG = ROOT / "paper" / "figures" / "fig5_uav_canoas.png"

X0, Y1, RES_M = 476500.0, 6693050.0, 0.6103515625


def slice_utm(x0, y0, x1, y1):
    c0, c1 = int((x0 - X0) / RES_M), int((x1 - X0) / RES_M)
    r0, r1 = int((Y1 - y1) / RES_M), int((Y1 - y0) / RES_M)
    return slice(r0, r1), slice(c0, c1)


def main() -> None:
    with rasterio.open(UAV_TIF) as du, rasterio.open(SAT_TIF) as ds:
        uav = np.transpose(du.read(), (1, 2, 0))
        sat = np.transpose(ds.read(), (1, 2, 0))

    stats = json.loads(STATS_JSON.read_text())

    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig = plt.figure(figsize=(7.1, 2.35), dpi=200)
    gs = GridSpec(1, 4, width_ratios=[1.0, 1.0, 0.42, 1.38], wspace=0.08)

    rz, cz = slice_utm(481000, 6691700, 481600, 6692300)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(sat[rz, cz])
    ax0.set_title("(a) Pre-flood Maxar (Feb 2024)", fontsize=7.2, pad=3)
    ax0.set_xticks([])
    ax0.set_yticks([])

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(uav[rz, cz])
    ax1.set_title("(b) Post-flood UAV (May 2024)", fontsize=7.2, pad=3)
    ax1.set_xticks([])
    ax1.set_yticks([])

    # (c) Barras horizontais com IC 95% hierárquico
    ax2 = fig.add_subplot(gs[0, 3])
    labels_map = {
        "straight": "Straight (100m)",
        "lawnmower": "Lawnmower",
        "straight_150": "Straight 150m",
        "random": "Random",
        "ppo@sampled": "PPO (sampled)",
        "ppo@argmax": "PPO (argmax)",
        "greedy_map": "Greedy (map)",
    }
    colors_map = {
        "straight": "#1f77b4",
        "lawnmower": "#4c9ed9",
        "straight_150": "#7eb6e6",
        "random": "#7f7f7f",
        "ppo@sampled": "#ff7f0e",
        "ppo@argmax": "#ffb066",
        "greedy_map": "#d62728",
    }
    methods = stats["methods"]
    y_pos = np.arange(len(methods))[::-1]
    vals = [m["success_pct"] for m in methods]
    err_lo = [m["success_pct"] - m["ci_low_pct"] for m in methods]
    err_hi = [m["ci_high_pct"] - m["success_pct"] for m in methods]
    cols = [colors_map[m["key"]] for m in methods]
    lbls = [labels_map[m["key"]] for m in methods]

    ax2.barh(y_pos, vals, xerr=[err_lo, err_hi], color=cols, height=0.68, capsize=2.2, error_kw={"lw": 0.9})
    for y, v, hi in zip(y_pos, vals, err_hi):
        ax2.text(v + hi + 1.0, y, f"{v:.1f}%", va="center", fontsize=6.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(lbls, fontsize=7.0)
    ax2.set_xlim(0, 48)
    ax2.set_xlabel("Success (%) — 95% hierarchical CI", fontsize=7.5)
    ax2.set_title("(c) Canoas UAV (64× 1 km windows)", fontsize=7.2, pad=3)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.19)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
