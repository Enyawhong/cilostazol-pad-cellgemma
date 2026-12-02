"""Generate publication-grade 3-panel summary figure for the Cilostazol PAD study."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_FIG = Path("figures/cilostazol_pad_summary.png")


def main() -> None:
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

    kt_path = Path("outputs/pad_killtest/all_runs.csv")
    if not kt_path.exists():
        kt_path = Path("results/pad_killtest_all_runs.csv")
    sc_path = Path("outputs/pad_sanity_check/sanity_check_runs.csv")
    if not sc_path.exists():
        sc_path = Path("results/gse233882_sanity_check_runs.csv")

    kt_runs = pd.read_csv(kt_path)
    sc_runs = pd.read_csv(sc_path)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), dpi=300)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.80, bottom=0.17, wspace=0.28)

    # Colorblind-safe palette
    C_CILO = "#0072B2"   # deep blue
    C_PENT = "#E69F00"   # amber
    C_ASP = "#999999"    # slate grey
    C_MIL = "#CC79A7"    # muted magenta
    C_SMC = "#0072B2"
    C_EC = "#D55E00"     # vermilion

    # ------------------------------------------------------------------
    # PANEL A: Empirical PDE3A asymmetry across 3 independent human cohorts
    # ------------------------------------------------------------------
    ax = axes[0]
    cohorts = [
        "Ageing Atlas\n(Healthy, 19k cells)",
        "GSE235143\n(PAD, 106k cells)",
        "GSE233882\n(PAD, 58k nuclei)",
    ]
    smc_vals = [0.147, 0.218, 0.743]
    ec_vals = [0.001, 0.0074, 0.0197]
    ratios = ["~147x", "~30x", "~38x"]

    x = np.arange(len(cohorts))
    w = 0.34
    b1 = ax.bar(x - w / 2, smc_vals, width=w, color=C_SMC, label="VSMC / Pericyte", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, ec_vals, width=w, color=C_EC, label="Capillary / Vascular EC", edgecolor="black", linewidth=0.6)

    for i, (sv, ev, rat) in enumerate(zip(smc_vals, ec_vals, ratios)):
        ax.text(x[i] - w / 2, sv + 0.025, f"{sv:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_SMC)
        ax.text(x[i] + w / 2, ev + 0.025, f"{ev:.3f}", ha="center", va="bottom", fontsize=8.5, color=C_EC)
        ax.text(x[i], sv + 0.095, rat, ha="center", va="bottom", fontsize=9.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="#EEF5FB", ec=C_SMC, lw=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, fontsize=9)
    ax.set_ylabel("Pseudobulk PDE3A Expression\n(Tahoe-scaled log1p)")
    ax.set_ylim(0, 0.96)
    ax.set_title("A. Empirical Human Muscle PDE3A Target Bed\n(3 Independent Human Cohorts)", pad=10)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # PANEL B: Control-subtracted PAD Pericyte_SMC Kill-Test (0.5 uM, N=5)
    # ------------------------------------------------------------------
    ax = axes[1]
    pA = kt_runs[
        (kt_runs["part"] == "partA_controls")
        & (kt_runs["cell_type"] == "Pericyte_SMC")
        & (kt_runs["conc"] == "0.5 uM")
    ]
    drugs = ["Cilostazol", "Pentoxifylline", "Aspirin", "Milrinone"]
    drug_colors = [C_CILO, C_PENT, C_ASP, C_MIL]

    # Plot two side-by-side grouped bars per drug: PAD Disease Reversal & Angiogenesis/Paracrine
    metrics = [
        ("rev_gse235143_ct_full_rw", "PAD Disease Reversal\n(GSE235143, 1,804 genes)"),
        ("angiogenesis_paracrine_rw", "Angiogenesis / Paracrine\nProgram (VEGFA, ADM, ITGB1)"),
    ]
    x_m = np.arange(len(metrics))
    bw = 0.18
    offsets = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]

    rng = np.random.default_rng(42)
    for d_i, (drug, col) in enumerate(zip(drugs, drug_colors)):
        sub = pA[pA["drug"] == drug]
        means = [sub[m].mean() for m, _ in metrics]
        sds = [sub[m].std(ddof=1) for m, _ in metrics]
        pos = x_m + offsets[d_i]
        ax.bar(
            pos, means, width=bw * 0.9, color=col, alpha=0.88,
            edgecolor="black", linewidth=0.6, label=drug, zorder=2
        )
        ax.errorbar(pos, means, yerr=sds, fmt="none", ecolor="black", elinewidth=1.0, capsize=3, zorder=3)
        # Overlay individual N=5 replicate dots
        for m_i, (m_col, _) in enumerate(metrics):
            vals = sub[m_col].values
            jitter = rng.uniform(-0.025, 0.025, size=len(vals))
            ax.scatter(
                np.full(len(vals), pos[m_i]) + jitter, vals,
                s=18, color="white", edgecolor="black", linewidth=0.7, zorder=4
            )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
    # Significance brackets
    ax.annotate("p=0.0079 vs Asp & Pentox\np=0.0119 vs Mil", xy=(0 - 1.5 * bw, 3.85), xytext=(0.05, 4.35),
                ha="center", fontsize=8, fontweight="bold", color=C_CILO,
                arrowprops=dict(arrowstyle="->", color=C_CILO, lw=1.0))
    ax.annotate("p=0.045 vs Asp\np=0.026 vs Mil", xy=(1 - 1.5 * bw, 4.18), xytext=(1.05, 4.55),
                ha="center", fontsize=8, fontweight="bold", color=C_CILO,
                arrowprops=dict(arrowstyle="->", color=C_CILO, lw=1.0))

    ax.set_xticks(x_m)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=9)
    ax.set_ylabel("CellGemma Rank-Weighted Score (N=5)")
    ax.set_ylim(-2.6, 5.45)
    ax.set_title("B. Control-Subtracted PAD Pericyte/SMC Screen\n(GSE235143 at 0.5 uM Free Drug)", pad=10)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5, ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # PANEL C: Non-Monotonic Free-Drug Window (GSE235143 + GSE233882 Replication)
    # ------------------------------------------------------------------
    ax = axes[2]
    doses = ["0.05 uM", "0.5 uM", "5 uM"]
    x_d = np.arange(len(doses))

    # GSE235143 PAD Pericyte_SMC Cilostazol vs Aspirin & Pentoxifylline across doses
    g1_cilo = [kt_runs[(kt_runs["part"] == "partA_controls") & (kt_runs["cell_type"] == "Pericyte_SMC") & (kt_runs["drug"] == "Cilostazol") & (kt_runs["conc"] == c)]["angiogenesis_paracrine_rw"] for c in doses]
    g1_pent = [kt_runs[(kt_runs["part"] == "partA_controls") & (kt_runs["cell_type"] == "Pericyte_SMC") & (kt_runs["drug"] == "Pentoxifylline") & (kt_runs["conc"] == c)]["angiogenesis_paracrine_rw"] for c in doses]
    g1_ribo = [kt_runs[(kt_runs["part"] == "partA_controls") & (kt_runs["cell_type"] == "Pericyte_SMC") & (kt_runs["drug"] == "Cilostazol") & (kt_runs["conc"] == c)]["ribosomal_translation_rw"] for c in doses]

    # GSE233882 replication (0.05 & 0.5 uM)
    g2_cilo = [sc_runs[(sc_runs["check"] == "gse233882_rep") & (sc_runs["cell_type"] == "Pericyte_SMC") & (sc_runs["pert_name"] == "Cilostazol") & (sc_runs["conc"] == c)]["angiogenesis_paracrine_rw"] for c in ["0.05 uM", "0.5 uM"]]

    # Shaded optimal free-drug delivery window
    ax.axvspan(-0.22, 1.22, color="#E6F4EA", alpha=0.75, zorder=0, label="Optimal Free Window (0.05-0.5 uM)")
    ax.axvspan(1.65, 2.35, color="#FCE8E6", alpha=0.65, zorder=0, label="High-Dose Ribosomal Shutdown")

    ax.errorbar(x_d, [s.mean() for s in g1_cilo], yerr=[s.std(ddof=1)/np.sqrt(5) for s in g1_cilo],
                marker="o", lw=2.3, ms=7, color=C_CILO, capsize=4, label="Cilostazol Angio (GSE235143)", zorder=4)
    ax.errorbar([0, 1], [s.mean() for s in g2_cilo], yerr=[s.std(ddof=1)/np.sqrt(5) for s in g2_cilo],
                marker="s", lw=2.0, ms=6.5, ls="--", color="#009E73", capsize=4, label="Cilostazol Angio (GSE233882 Rep.)", zorder=4)
    ax.errorbar(x_d, [s.mean() for s in g1_pent], yerr=[s.std(ddof=1)/np.sqrt(5) for s in g1_pent],
                marker="^", lw=1.7, ms=6, color=C_PENT, capsize=3, label="Pentoxifylline Angio (GSE235143)", zorder=3)
    ax.errorbar(x_d, [s.mean() for s in g1_ribo], yerr=[s.std(ddof=1)/np.sqrt(5) for s in g1_ribo],
                marker="D", lw=1.8, ms=5.5, ls=":", color="#D55E00", capsize=3, label="Cilostazol Ribosomal Score", zorder=3)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.annotate("p=0.0079 vs Asp & Pentox\n(Both PAD Cohorts)", xy=(0.45, 5.32), ha="center", fontsize=8, fontweight="bold", color="#006B4F")
    ax.annotate("Translation\nSuppression\n(-3.90)", xy=(2, -3.90), xytext=(1.38, -4.65),
                ha="center", fontsize=8, fontweight="bold", color="#B23B00",
                arrowprops=dict(arrowstyle="->", color="#B23B00", lw=1.0))

    ax.set_xticks(x_d)
    ax.set_xticklabels(["0.05 uM\n(Oral Free)", "0.5 uM\n(Sustained Local)", "5 uM\n(High Bolus)"], fontsize=9)
    ax.set_ylabel("Mean Score +/- SEM (N=5)")
    ax.set_ylim(-6.2, 6.4)
    ax.set_xlim(-0.35, 2.45)
    ax.set_title("C. Biphasic Free-Drug Window Across 2 PAD Cohorts\n(Sustained Low-uM Beats High Bolus)", pad=10)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", loc="upper right", fontsize=7.3)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(
        "In Silico CellGemma Screen of Cilostazol in Human PAD Skeletal Muscle: VSMC/Pericyte PDE3A Paracrine Angiogenesis Hypothesis",
        fontsize=13, fontweight="bold", y=0.955
    )
    fig.text(
        0.5, 0.025,
        "Model: google/cellgemma-e4b (Tahoe decoder, N=5 reps/condition, Mann-Whitney U). Human data: Skeletal Muscle Ageing Atlas (19k), GSE235143 PAD (106k), GSE233882 PAD (58k). Hypothesis-generating; wet-lab validation required.",
        ha="center", fontsize=8.5, style="italic", color="#444444"
    )

    fig.savefig(OUT_FIG, dpi=300)
    print(f"Saved figure to {OUT_FIG.resolve()}")


if __name__ == "__main__":
    main()
