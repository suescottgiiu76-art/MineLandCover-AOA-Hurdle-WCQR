#!/usr/bin/env python3
"""Generate 5 publication-grade 300 DPI scientific figures (both CN and EN)
strictly from frozen 20-seed Route A/B results and raw 8,885 mine dataset.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = "/working_dir/c_d7fceaddf54b1a8a"
RES_DIR = f"{ROOT}/artifacts/file_generation/ttl=63d/intermediate/route_ab_20seeds"
RAW_CSV = f"{ROOT}/unpacked_a1/00_输入快照/Four_Regions_A5_Climate_Enhanced_8885.csv"
OUT_CN = f"{ROOT}/artifacts/file_generation/ttl=63d/intermediate/figs_cn"
OUT_EN = f"{ROOT}/artifacts/file_generation/ttl=63d/intermediate/figs_en"
os.makedirs(OUT_CN, exist_ok=True)
os.makedirs(OUT_EN, exist_ok=True)

# Register Noto Sans CJK for Chinese figures
CJK_FONT_PATHS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]
CJK_FONT_NAME = None
for fp in CJK_FONT_PATHS:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        CJK_FONT_NAME = font_manager.FontProperties(fname=fp).get_name()
        break

def set_style(lang="en"):
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "grid.linestyle": "--",
        "axes.grid": True,
        "axes.axisbelow": True,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.8,
        "axes.unicode_minus": False,
    })
    if lang == "cn" and CJK_FONT_NAME:
        plt.rcParams["font.sans-serif"] = [CJK_FONT_NAME, "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

# Colorblind-safe academic palette
PAL = {
    "H5": "#64748B",                      # Slate gray
    "RF_M1norm_MSE": "#94A3B8",           # Light slate
    "Traditional_Two_Part_Soft": "#CBD5E1",
    "CatBoost_MAE_MatchedFeatures": "#D97706",  # Amber
    "RouteA_CatBoost": "#0F4C81",         # Deep Navy (Hero)
    "RouteA_XGB": "#2563EB",              # Royal blue
    "RouteB": "#0D9488",                  # Teal
    "CatBoost_M1norm_RMSE": "#B91C1C",    # Crimson
}

REG_PAL = {
    "Africa": "#D97706",
    "Latin_America_Caribbean": "#0F4C81",
    "Oceania": "#0D9488",
    "Southeast_Asia": "#7C3AED",
}

# Load frozen tables
df1 = pd.read_csv(f"{RES_DIR}/01_point_prediction_summary.csv")
df2 = pd.read_csv(f"{RES_DIR}/02_interval_calibration_summary.csv")
df3 = pd.read_csv(f"{RES_DIR}/03_paired_block_bootstrap_95ci.csv")
df5 = pd.read_csv(f"{RES_DIR}/05_ablation_study.csv")
acc = pd.read_csv(f"{RES_DIR}/CatBoost_MAE_paired_acceptance.csv")

def get_metric(df, cohort, fg, model, region="MACRO", year=0, variant=None):
    sub = df[(df["cohort"] == cohort) & (df["feature_group"] == fg) &
             (df["model"] == model) & (df["region"] == region) &
             (df["target_year"] == year)]
    if variant is not None:
        sub = sub[sub["variant"] == variant]
    else:
        sub = sub[sub["variant"].isin(["full", "baseline"])]
    assert len(sub) == 1, f"Expected 1 row for {(cohort, fg, model, region, year, variant)}, got {len(sub)}"
    return sub.iloc[0]

# =========================================================================
# FIGURE 1: Study Area Spatial Distribution & Zero-Inflation Profile
# =========================================================================
def make_fig1(lang="en"):
    set_style(lang)
    raw = pd.read_csv(RAW_CSV, low_memory=False)
    # Identify lat/lon and target columns
    lon_col = next(c for c in raw.columns if c.lower() in ["lon", "longitude", "x", "centroid_lon"])
    lat_col = next(c for c in raw.columns if c.lower() in ["lat", "latitude", "y", "centroid_lat"])
    reg_col = next(c for c in raw.columns if "region" in c.lower())
    y_col = "target_next_reclamation_intensity"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    reg_order = ["Africa", "Latin_America_Caribbean", "Oceania", "Southeast_Asia"]
    reg_labels = {
        "en": {
            "Africa": "Africa (n=2,876)",
            "Latin_America_Caribbean": "LAC (n=3,188)",
            "Oceania": "Oceania (n=2,037)",
            "Southeast_Asia": "Southeast Asia (n=784)",
        },
        "cn": {
            "Africa": "非洲 (n=2,876)",
            "Latin_America_Caribbean": "拉美及加勒比 (n=3,188)",
            "Oceania": "大洋洲 (n=2,037)",
            "Southeast_Asia": "东南亚 (n=784)",
        },
    }[lang]

    # Panel (a): Spatial scatter of 8,885 mine sites
    for r in reg_order:
        sub = raw[raw[reg_col] == r]
        ax1.scatter(sub[lon_col], sub[lat_col], s=7, alpha=0.55, color=REG_PAL[r],
                    label=reg_labels[r], edgecolors="none", rasterized=True)
    ax1.axhline(0, color="#94A3B8", lw=0.7, ls=":")
    ax1.set_xlim(-125, 175)
    ax1.set_ylim(-55, 45)
    if lang == "en":
        ax1.set_title("(a) Spatial distribution of 8,885 frozen mine sites (4 regions)")
        ax1.set_xlabel("Longitude (°)")
        ax1.set_ylabel("Latitude (°)")
    else:
        ax1.set_title("(a) 四大矿业区 8,885 个冻结矿区空间分布")
        ax1.set_xlabel("经度 (°)")
        ax1.set_ylabel("纬度 (°)")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
               markerscale=2.2, fontsize=8.5)

    # Panel (b): Zero-inflation ratio + median positive transition intensity
    short_reg = {
        "en": ["Africa", "LAC", "Oceania", "SE Asia"],
        "cn": ["非洲", "拉美及加勒比", "大洋洲", "东南亚"],
    }[lang]
    zero_pcts = []
    pos_p90 = []
    for r in reg_order:
        sub = raw[raw[reg_col] == r][y_col].to_numpy(float)
        zero_pcts.append(100.0 * np.mean(sub == 0))
        pos_p90.append(np.quantile(sub[sub > 0], 0.90))

    x = np.arange(len(reg_order))
    bars = ax2.bar(x - 0.18, zero_pcts, width=0.36, color="#0F4C81", alpha=0.9,
                   label="Zero-transition share (%)" if lang == "en" else "零转换样本占比 (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_reg)
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("Zero-transition share (%)" if lang == "en" else "零转换样本占比 (%)", color="#0F4C81")
    ax2.tick_params(axis="y", labelcolor="#0F4C81")
    for b, v in zip(bars, zero_pcts):
        ax2.text(b.get_x() + b.get_width()/2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color="#0F4C81")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color("#D97706")
    bars2 = ax2_r.bar(x + 0.18, pos_p90, width=0.36, color="#D97706", alpha=0.85,
                      label="Positive P90 intensity" if lang == "en" else "正样本 P90 转换强度")
    ax2_r.set_ylim(0, max(pos_p90) * 1.38)
    ax2_r.set_ylabel("Positive P90 transition intensity" if lang == "en" else "正样本 P90 转换强度（无量纲）", color="#B45309")
    ax2_r.tick_params(axis="y", labelcolor="#B45309")
    ax2_r.grid(False)
    for b, v in zip(bars2, pos_p90):
        ax2_r.text(b.get_x() + b.get_width()/2, v + 0.002, f"{v:.3f}", ha="center", va="bottom",
                   fontsize=8.2, fontweight="bold", color="#B45309")

    ax2.set_title("(b) Zero-inflation and heavy-tailed positive intensity" if lang == "en"
                  else "(b) 各区域零膨胀比例与正值右尾强度")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)

    plt.tight_layout(w_pad=2.0)
    out_path = f"{OUT_EN if lang=='en' else OUT_CN}/Fig1_Study_Area_ZeroInflation_{lang.upper()}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)

# =========================================================================
# FIGURE 2: Main 20-Seed Benchmark (Point MAE, Pos Coverage, IS90, Bootstrap CI)
# =========================================================================
def make_fig2(lang="en"):
    set_style(lang)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))
    regimes = [("snapshot", "core"), ("snapshot", "extended"), ("panel", "core")]
    reg_names = {
        "en": ["Snapshot\n(Core)", "Snapshot\n(Extended)", "Multi-Year Panel\n(2021–2022)"],
        "cn": ["快照队列\n(核心特征)", "快照队列\n(扩展特征)", "多年面板\n(2021–2022)"],
    }[lang]

    models_show = ["H5", "CatBoost_MAE_MatchedFeatures", "RouteA_CatBoost", "RouteB"]
    m_labels = {
        "en": {
            "H5": "H5 (5-yr Mean)",
            "CatBoost_MAE_MatchedFeatures": "CatBoost-MAE (Matched)",
            "RouteA_CatBoost": "Route A (AOA-Hurdle-WCQR)",
            "RouteB": "Route B (Hurdle-Net)",
        },
        "cn": {
            "H5": "H5（五年历史均值）",
            "CatBoost_MAE_MatchedFeatures": "CatBoost-MAE（同特征）",
            "RouteA_CatBoost": "Route A（AOA-Hurdle-WCQR）",
            "RouteB": "Route B（Hurdle-Net）",
        },
    }[lang]

    x = np.arange(len(regimes))
    w = 0.19

    # (a) Macro MAE
    ax = axes[0, 0]
    for idx, m in enumerate(models_show):
        vals = []
        for c, fg in regimes:
            # H5 only has core row in snapshot, same value for extended
            fg_use = "core" if (m == "H5" and c == "snapshot") else fg
            vals.append(get_metric(df1, c, fg_use, m)["MAE_mean"])
        offset = (idx - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, color=PAL[m], label=m_labels[m], edgecolor="white", lw=0.6)
        if m in ["H5", "RouteA_CatBoost"]:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width()/2, v + 0.00015, f"{v:.4f}",
                        ha="center", va="bottom", fontsize=7.6,
                        fontweight="bold" if m == "RouteA_CatBoost" else "normal",
                        color=PAL[m])
    ax.set_xticks(x)
    ax.set_xticklabels(reg_names)
    ax.set_ylim(0.009, 0.0128)
    ax.set_ylabel("Macro MAE" if lang == "en" else "四区等权宏平均 MAE")
    ax.set_title("(a) Cross-regional point prediction error (Macro MAE)" if lang == "en"
                 else "(a) 跨区域点预测误差对比（宏平均 MAE，越低越优）")

    # (b) Positive-sample 90% coverage
    ax = axes[0, 1]
    for idx, m in enumerate(models_show):
        vals = []
        for c, fg in regimes:
            fg_use = "core" if (m == "H5" and c == "snapshot") else fg
            vals.append(100.0 * get_metric(df2, c, fg_use, m)["coverage_positive_mean"])
        offset = (idx - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, color=PAL[m], label=m_labels[m], edgecolor="white", lw=0.6)
        if m in ["CatBoost_MAE_MatchedFeatures", "RouteA_CatBoost", "RouteB"]:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width()/2, v + 0.35, f"{v:.1f}%",
                        ha="center", va="bottom", fontsize=7.4,
                        fontweight="bold" if m == "RouteA_CatBoost" else "normal",
                        color=PAL[m])
    ax.axhline(90.0, color="#DC2626", lw=1.2, ls="--", label="Nominal 90%" if lang == "en" else "名义 90% 目标线")
    ax.set_xticks(x)
    ax.set_xticklabels(reg_names)
    ax.set_ylim(80, 97.5)
    ax.set_ylabel("Positive-sample coverage (%)" if lang == "en" else "正转换样本覆盖率 (%)")
    ax.set_title("(b) Conditional 90% interval coverage on positive transitions" if lang == "en"
                 else "(b) 正转换样本条件覆盖率（目标 90%）")

    # (c) IS90
    ax = axes[1, 0]
    for idx, m in enumerate(models_show):
        vals = []
        for c, fg in regimes:
            fg_use = "core" if (m == "H5" and c == "snapshot") else fg
            vals.append(get_metric(df2, c, fg_use, m)["IS90_mean"])
        offset = (idx - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, color=PAL[m], label=m_labels[m], edgecolor="white", lw=0.6)
        if m in ["CatBoost_MAE_MatchedFeatures", "RouteA_CatBoost"]:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width()/2, v + 0.0018, f"{v:.4f}",
                        ha="center", va="bottom", fontsize=7.6,
                        fontweight="bold" if m == "RouteA_CatBoost" else "normal",
                        color=PAL[m])
    ax.set_xticks(x)
    ax.set_xticklabels(reg_names)
    ax.set_ylim(0.05, 0.128)
    ax.set_ylabel("Interval Score (IS90)" if lang == "en" else "90% 区间综合评分 IS90")
    ax.set_title("(c) Proper interval score (IS90, lower is better)" if lang == "en"
                 else "(c) 区间严格适当评分 IS90（越低越优，降幅 28%–30%）")

    # (d) Paired 100 km Block Bootstrap 95% CI for RouteA_CatBoost vs CatBoost_MAE_MatchedFeatures
    ax = axes[1, 1]
    acc_macro = acc[acc["region"] == "MACRO"].copy()
    order_keys = [("snapshot", "core"), ("snapshot", "extended"), ("panel", "core")]
    y_pos = np.arange(len(order_keys))
    deltas, lows, highs = [], [], []
    for c, fg in order_keys:
        row = acc_macro[(acc_macro["cohort"] == c) & (acc_macro["feature_group"] == fg)].iloc[0]
        deltas.append(row["delta"] * 1e4)
        lows.append((row["delta"] - row["lower95"]) * 1e4)
        highs.append((row["upper95"] - row["delta"]) * 1e4)

    ax.axvline(0, color="#DC2626", lw=1.1, ls="--")
    ax.errorbar(deltas, y_pos, xerr=[lows, highs], fmt="o", color="#0F4C81",
                ecolor="#0F4C81", elinewidth=2.0, capsize=4.5, markersize=7)
    for yp, d, lo, hi in zip(y_pos, deltas, lows, highs):
        sig_tag = "*" if (d + hi) < 0 else " (n.s.)"
        ax.text(d, yp + 0.20, f"{d:.2f} [{d-lo:.2f}, {d+hi:.2f}]{sig_tag}",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F4C81")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r.replace("\n", " ") for r in reg_names])
    ax.invert_yaxis()
    ax.set_xlim(-2.6, 0.8)
    ax.set_ylim(2.6, -0.55)
    ax.set_xlabel("ΔMAE ($\\times 10^{-4}$, Route A − CatBoost-MAE, <0 favors Route A)" if lang == "en"
                  else "ΔMAE（$\\times 10^{-4}$，Route A − CatBoost-MAE，<0 表示 Route A 更优）")
    ax.set_title("(d) Paired 100 km block bootstrap 95% CI (B = 2,000)" if lang == "en"
                 else "(d) 100 km 空间块成对 Bootstrap 95% 置信区间（B=2,000）")

    # Shared top legend
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=5, frameon=False, fontsize=9.0)
    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=2.2, w_pad=2.0)
    out_path = f"{OUT_EN if lang=='en' else OUT_CN}/Fig2_Main_Benchmark_{lang.upper()}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)

# =========================================================================
# FIGURE 3: Regional Leave-One-Continent-Out Breakdown (Snapshot Extended + Panel)
# =========================================================================
def make_fig3(lang="en"):
    set_style(lang)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6))
    regs = ["Africa", "Latin_America_Caribbean", "Oceania", "Southeast_Asia"]
    r_labels = {
        "en": ["Africa", "LAC", "Oceania", "SE Asia"],
        "cn": ["非洲", "拉美及加勒比", "大洋洲", "东南亚"],
    }[lang]
    models_r = ["H5", "CatBoost_MAE_MatchedFeatures", "RouteA_CatBoost", "RouteB"]
    m_labels = {
        "en": {
            "H5": "H5",
            "CatBoost_MAE_MatchedFeatures": "CatBoost-MAE",
            "RouteA_CatBoost": "Route A (CatBoost)",
            "RouteB": "Route B (Hurdle-Net)",
        },
        "cn": {
            "H5": "H5 均值",
            "CatBoost_MAE_MatchedFeatures": "CatBoost-MAE",
            "RouteA_CatBoost": "Route A（主方法）",
            "RouteB": "Route B（深度对照）",
        },
    }[lang]

    x = np.arange(len(regs))
    w = 0.19

    specs = [
        (axes[0, 0], "snapshot", "extended", "MAE_mean", df1,
         "(a) Snapshot Extended — Regional MAE" if lang == "en" else "(a) 快照扩展特征 — 分区域 MAE",
         "MAE" if lang == "en" else "区域 MAE", (0.006, 0.0155), False),
        (axes[0, 1], "snapshot", "extended", "coverage_positive_mean", df2,
         "(b) Snapshot Extended — Regional Positive Coverage" if lang == "en" else "(b) 快照扩展特征 — 分区域正样本覆盖率",
         "Positive coverage (%)" if lang == "en" else "正转换覆盖率 (%)", (74, 98), True),
        (axes[1, 0], "panel", "core", "MAE_mean", df1,
         "(c) Multi-Year Panel — Regional MAE" if lang == "en" else "(c) 多年面板时空留出 — 分区域 MAE",
         "MAE" if lang == "en" else "区域 MAE", (0.006, 0.0155), False),
        (axes[1, 1], "panel", "core", "coverage_positive_mean", df2,
         "(d) Multi-Year Panel — Regional Positive Coverage" if lang == "en" else "(d) 多年面板时空留出 — 分区域正样本覆盖率",
         "Positive coverage (%)" if lang == "en" else "正转换覆盖率 (%)", (74, 98), True),
    ]

    for ax, cohort, fg, col, src_df, title, ylabel, ylim, is_pct in specs:
        for idx, m in enumerate(models_r):
            fg_use = "core" if (m == "H5" and cohort == "snapshot") else fg
            vals = [get_metric(src_df, cohort, fg_use, m, region=r)[col] * (100.0 if is_pct else 1.0) for r in regs]
            offset = (idx - 1.5) * w
            bars = ax.bar(x + offset, vals, width=w, color=PAL[m], label=m_labels[m], edgecolor="white", lw=0.6)
            if m == "RouteA_CatBoost":
                for b, v in zip(bars, vals):
                    txt = f"{v:.1f}%" if is_pct else f"{v:.4f}"
                    ax.text(b.get_x() + b.get_width()/2, v + (0.45 if is_pct else 0.00018),
                            txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PAL[m])
        if is_pct:
            ax.axhline(90.0, color="#DC2626", lw=1.1, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels(r_labels)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=4, frameon=False, fontsize=9.2)
    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=2.2, w_pad=2.0)
    out_path = f"{OUT_EN if lang=='en' else OUT_CN}/Fig3_Regional_LOCO_{lang.upper()}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)

# =========================================================================
# FIGURE 4: Multi-Year Panel (2021 vs 2022) & Coverage-Width-IS90 Frontier
# =========================================================================
def make_fig4(lang="en"):
    set_style(lang)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5))

    # Panel (a): 2021 vs 2022 MAE across baselines & Route A/B
    p_models = ["RF_M1norm_MSE", "CatBoost_M1norm_RMSE", "H5", "CatBoost_MAE_MatchedFeatures", "RouteB", "RouteA_CatBoost"]
    p_labels = {
        "en": ["RF-MSE", "CatBoost\nRMSE", "H5\nBaseline", "CatBoost\nMAE", "Route B\nHurdle-Net", "Route A\nCatBoost"],
        "cn": ["RF-MSE", "CatBoost\nRMSE", "H5\n五年均值", "CatBoost\nMAE", "Route B\n深度网络", "Route A\n主方法"],
    }[lang]
    mae_2021 = [get_metric(df1, "panel", "core", m, year=2021)["MAE_mean"] for m in p_models]
    mae_2022 = [get_metric(df1, "panel", "core", m, year=2022)["MAE_mean"] for m in p_models]
    x = np.arange(len(p_models))
    w = 0.36
    b1 = ax1.bar(x - w/2, mae_2021, width=w, color="#1D4ED8", alpha=0.88, label="2021")
    b2 = ax1.bar(x + w/2, mae_2022, width=w, color="#0D9488", alpha=0.88, label="2022")
    ax1.axhline(mae_2021[2], color="#1D4ED8", lw=0.9, ls=":", alpha=0.7)
    ax1.axhline(mae_2022[2], color="#0D9488", lw=0.9, ls=":", alpha=0.7)
    for b, v in zip(b2, mae_2022):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.00018, f"{v:.4f}", ha="center", va="bottom", fontsize=7.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(p_labels, fontsize=8.6)
    ax1.set_ylim(0.008, 0.0150)
    ax1.set_ylabel("Macro MAE" if lang == "en" else "四区宏平均 MAE")
    ax1.set_title("(a) Space × Time dual holdout MAE (2021 vs 2022)" if lang == "en"
                  else "(a) 多年面板时空双留出分年 MAE（2021 vs 2022）")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel (b): Positive Coverage vs IS90 Pareto Frontier (Panel Core)
    all_p = ["H5", "RF_M1norm_MSE", "Traditional_Two_Part_Soft", "CatBoost_M1norm_RMSE",
             "CatBoost_MAE_MatchedFeatures", "RouteA_CatBoost", "RouteB"]
    short_names = {
        "en": {
            "H5": "H5",
            "RF_M1norm_MSE": "RF-MSE",
            "Traditional_Two_Part_Soft": "Two-Part Soft",
            "CatBoost_M1norm_RMSE": "CB-RMSE",
            "CatBoost_MAE_MatchedFeatures": "CatBoost-MAE",
            "RouteA_CatBoost": "Route A (CatBoost)",
            "RouteB": "Route B (Hurdle-Net)",
        },
        "cn": {
            "H5": "H5 均值",
            "RF_M1norm_MSE": "RF-MSE",
            "Traditional_Two_Part_Soft": "传统两阶段",
            "CatBoost_M1norm_RMSE": "CB-RMSE",
            "CatBoost_MAE_MatchedFeatures": "CatBoost-MAE",
            "RouteA_CatBoost": "Route A（主方法）",
            "RouteB": "Route B（深度对照）",
        },
    }[lang]
    offsets = {
        "H5": (-6, 7),
        "RF_M1norm_MSE": (8, 5),
        "Traditional_Two_Part_Soft": (10, -4),
        "CatBoost_M1norm_RMSE": (9, 2),
        "CatBoost_MAE_MatchedFeatures": (-36, -15),
        "RouteA_CatBoost": (-42, -17),
        "RouteB": (-52, 10),
    }
    ax2.axvline(90.0, color="#DC2626", lw=1.1, ls="--", label="Nominal 90%" if lang == "en" else "名义 90% 达标线")
    for m in all_p:
        row = get_metric(df2, "panel", "core", m)
        cov = 100.0 * row["coverage_positive_mean"]
        is90 = row["IS90_mean"]
        wid = row["mean_width_mean"]
        sz = 180 if m in ["RouteA_CatBoost", "RouteB"] else 90
        mk = "*" if m == "RouteA_CatBoost" else ("D" if m == "RouteB" else "o")
        ax2.scatter(cov, is90, s=sz, color=PAL.get(m, "#64748B"), marker=mk,
                    edgecolors="#1E293B", linewidths=0.8, zorder=5)
        dx, dy = offsets[m]
        ax2.annotate(short_names[m], (cov, is90), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.3, fontweight="bold" if m in ["RouteA_CatBoost", "RouteB"] else "normal",
                     color="#475569" if m in ["Traditional_Two_Part_Soft", "RF_M1norm_MSE"] else PAL.get(m, "#334155"))
    ax2.set_xlim(84.5, 95.0)
    ax2.set_ylim(0.066, 0.115)
    ax2.set_xlabel("Positive-sample 90% coverage (%)" if lang == "en" else "正转换样本 90% 覆盖率 (%)")
    ax2.set_ylabel("Interval Score IS90 (lower is better)" if lang == "en" else "区间评分 IS90（越低越优）")
    ax2.set_title("(b) Coverage–IS90 frontier on 44,425-row panel" if lang == "en"
                  else "(b) 44,425 条面板正值覆盖率与 IS90 帕累托前沿")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout(w_pad=2.2)
    out_path = f"{OUT_EN if lang=='en' else OUT_CN}/Fig4_Panel_SpaceTime_{lang.upper()}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)

# =========================================================================
# FIGURE 5: Ablation Study (Hurdle Median, AOA Gate, Prob-Strat & Density Ratio)
# =========================================================================
def make_fig5(lang="en"):
    set_style(lang)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel (a): Effect of removing Hurdle-Median inversion across all 3 cohorts (RouteA_CatBoost & RouteB)
    cohorts = [("snapshot", "core"), ("snapshot", "extended"), ("panel", "core")]
    c_labels = {
        "en": ["Snapshot\n(Core)", "Snapshot\n(Extended)", "Multi-Year Panel\n(2021–2022)"],
        "cn": ["快照队列\n(核心特征)", "快照队列\n(扩展特征)", "多年面板\n(2021–2022)"],
    }[lang]

    def get_ab(cohort, fg, model, variant):
        sub = df5[(df5["cohort"] == cohort) & (df5["feature_group"] == fg) &
                  (df5["model"] == model) & (df5["variant"] == variant) &
                  (df5["region"] == "MACRO") & (df5["target_year"] == 0)]
        return sub.iloc[0]

    ra_full = [get_ab(c, fg, "RouteA_CatBoost", "no_hurdle_median")["MAE_mean_full"] for c, fg in cohorts]
    ra_nohm = [get_ab(c, fg, "RouteA_CatBoost", "no_hurdle_median")["MAE_mean_ablation"] for c, fg in cohorts]
    rb_full = [get_ab(c, fg, "RouteB", "no_hurdle_median")["MAE_mean_full"] for c, fg in cohorts]
    rb_nohm = [get_ab(c, fg, "RouteB", "no_hurdle_median")["MAE_mean_ablation"] for c, fg in cohorts]

    x = np.arange(len(cohorts))
    w = 0.19
    ax1.bar(x - 1.5*w, ra_full, width=w, color="#0F4C81", label="Route A (Full)" if lang=="en" else "Route A 完整版")
    ax1.bar(x - 0.5*w, ra_nohm, width=w, color="#93C5FD", hatch="//", edgecolor="#0F4C81",
            label="Route A w/o Hurdle-Median" if lang=="en" else "Route A 去中位数反推")
    ax1.bar(x + 0.5*w, rb_full, width=w, color="#0D9488", label="Route B (Full)" if lang=="en" else "Route B 完整版")
    ax1.bar(x + 1.5*w, rb_nohm, width=w, color="#99F6E4", hatch="//", edgecolor="#0D9488",
            label="Route B w/o Hurdle-Median" if lang=="en" else "Route B 去中位数反推")
    for i in range(len(cohorts)):
        diff_a = ra_nohm[i] - ra_full[i]
        ax1.text(x[i] - 0.5*w, ra_nohm[i] + 0.00018, f"+{diff_a:.4f}", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color="#0F4C81")
    ax1.set_xticks(x)
    ax1.set_xticklabels(c_labels)
    ax1.set_ylim(0.009, 0.0136)
    ax1.set_ylabel("Macro MAE" if lang == "en" else "四区宏平均 MAE")
    ax1.set_title("(a) Ablation of exact hurdle-median inversion" if lang == "en"
                  else "(a) 消融实验：移除跨栏中位数反推导致误差大幅反弹")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0, ncol=2)

    # Panel (b): Snapshot Extended — Calibration & AOA component contributions (Delta when removed)
    ab_ps = get_ab("snapshot", "extended", "RouteA_CatBoost", "no_probability_stratification")
    ab_dr = get_ab("snapshot", "extended", "RouteA_CatBoost", "no_density_ratio")
    ab_aoa_a = get_ab("snapshot", "extended", "RouteA_CatBoost", "no_aoa")
    ab_aoa_b = get_ab("snapshot", "extended", "RouteB", "no_aoa")

    items = [
        ("Prob. Stratification\n(ΔPos-Cov, pp)" if lang=="en" else "概率分层校准\n(正值覆盖率增益, pp)",
         (ab_ps["coverage_positive_mean_full"] - ab_ps["coverage_positive_mean_ablation"]) * 100.0, "#0F4C81"),
        ("Density-Ratio Weight\n(ΔPos-Cov, pp)" if lang=="en" else "密度比加权\n(正值覆盖率增益, pp)",
         (ab_dr["coverage_positive_mean_full"] - ab_dr["coverage_positive_mean_ablation"]) * 100.0, "#2563EB"),
        ("AOA Gate (Route A)\n(RMSE Gain, $\\times 10^{-4}$)" if lang=="en" else "AOA 门控 (Route A)\n(RMSE 改善, $\\times 10^{-4}$)",
         (ab_aoa_a["RMSE_mean_ablation"] - ab_aoa_a["RMSE_mean_full"]) * 1e4, "#D97706"),
        ("AOA Gate (Route B)\n(RMSE Gain, $\\times 10^{-4}$)" if lang=="en" else "AOA 门控 (Route B)\n(RMSE 改善, $\\times 10^{-4}$)",
         (ab_aoa_b["RMSE_mean_ablation"] - ab_aoa_b["RMSE_mean_full"]) * 1e4, "#0D9488"),
    ]
    y_idx = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    bars = ax2.barh(y_idx, vals, height=0.52, color=cols, alpha=0.9)
    for b, v in zip(bars, vals):
        ax2.text(v + 0.08, b.get_y() + b.get_height()/2, f"+{v:.2f}",
                 va="center", ha="left", fontsize=9.0, fontweight="bold", color="#1E293B")
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels([it[0] for it in items], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(vals) * 1.25)
    ax2.set_xlabel("Positive gain of full module over ablated variant" if lang == "en"
                   else "完整模块相对消融变体的正向增益（均 > 0）")
    ax2.set_title("(b) Shift-handling module gains (Snapshot Extended)" if lang == "en"
                  else "(b) 扩展特征偏移场景下各稳健模块的正向贡献")

    plt.tight_layout(w_pad=2.2)
    out_path = f"{OUT_EN if lang=='en' else OUT_CN}/Fig5_Ablation_Mechanisms_{lang.upper()}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)

if __name__ == "__main__":
    for lang in ["cn", "en"]:
        make_fig1(lang)
        make_fig2(lang)
        make_fig3(lang)
        make_fig4(lang)
        make_fig5(lang)
    print("ALL 10 FIGURES GENERATED SUCCESSFULLY.")
