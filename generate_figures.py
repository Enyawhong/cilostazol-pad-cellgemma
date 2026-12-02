"""Generate v1.1.0 publication-grade 3-panel summary figure (zero seed pseudoreplication).

Panel A: Empirical human skeletal muscle PDE3A target asymmetry across 3 independent cohorts.
Panel B: Paired within-donor CellGemma angiogenesis screen across N=24 truly independent
         human donors (3 seeds collapsed to 1 score/donor; N=6 PAD patients highlighted).
Panel C: Paired within-donor biphasic dose comparison (0.5 uM vs. 5 uM) across N=24 donors
         showing peak angiogenesis at 0.5 uM vs. severe ribosomal shutdown at 5 uM.
"""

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

    donor_path = Path("outputs/v1_1_patient_paired/donor_level_collapsed_scores.csv")
    if not donor_path.exists():
        donor_path = Path("results/v1_1_donor_level_collapsed_scores.csv")
    df = pd.read_csv(donor_path)
    smc = df[df["cell_type"] == "Pericyte_SMC"].copy()

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.9), dpi=300)
    fig.subplots_adjust(left=0.048, right=0.985, top=0.80, bottom=0.17, wspace=0.28)

    C_CILO = "#0072B2"   # deep blue
    C_PENT = "#E69F00"   # amber
    C_ASP = "#888888"    # grey
    C_MIL = "#CC79A7"    # magenta
    C_PAD = "#D55E00"    # vermilion highlight for biopsy-proven PAD patients
    C_EC = "#D55E00"

    # ------------------------------------------------------------------
    # PANEL A: Empirical PDE3A asymmetry across 3 independent human cohorts
    # ------------------------------------------------------------------
    ax = axes[0]
    cohorts = [
        "Ageing Atlas\n(12 donors, 19k cells)",
        "GSE235143\n(7 donors, 106k cells)",
        "GSE233882\n(5 donors, 58k nuclei)",
    ]
    smc_vals = [0.147, 0.218, 0.743]
    ec_vals = [0.001, 0.0074, 0.0197]
    ratios = ["~147x", "~30x", "~38x"]

    x = np.arange(len(cohorts))
    w = 0.34
    ax.bar(x - w / 2, smc_vals, width=w, color=C_CILO, label="VSMC / Pericyte", edgecolor="black", linewidth=0.6)
    ax.bar(x + w / 2, ec_vals, width=w, color=C_EC, label="Capillary / Vascular EC", edgecolor="black", linewidth=0.6)

    for i, (sv, ev, rat) in enumerate(zip(smc_vals, ec_vals, ratios)):
        ax.text(x[i] - w / 2, sv + 0.024, f"{sv:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_CILO)
        ax.text(x[i] + w / 2, ev + 0.024, f"{ev:.3f}", ha="center", va="bottom", fontsize=8.5, color=C_EC)
        ax.text(
            x[i], sv + 0.095, rat, ha="center", va="bottom", fontsize=9.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="#EEF5FB", ec=C_CILO, lw=0.8),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, fontsize=8.7)
    ax.set_ylabel("Pseudobulk PDE3A Expression\n(Tahoe-scaled log1p)")
    ax.set_ylim(0, 0.96)
    ax.set_title("A. Empirical Human Muscle PDE3A Target Bed\n(3 Independent Human Cohorts)", pad=10)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # PANEL B: Paired Donor-Level Angiogenesis Screen (N=24 Independent Donors)
    # ------------------------------------------------------------------
    ax = axes[1]
    drugs_order = ["Cilostazol", "Pentoxifylline", "Aspirin", "Milrinone"]
    drug_colors = [C_CILO, C_PENT, C_ASP, C_MIL]
    sub05 = smc[smc["conc"] == "0.5 uM"]
    piv = sub05.pivot(index="donor_id", columns="drug", values="angiogenesis_paracrine_rw")
    status_map = sub05.drop_duplicates("donor_id").set_index("donor_id")["disease_status"].to_dict()

    x_pos = np.arange(len(drugs_order))
    rng = np.random.default_rng(7)

    # Boxplots (median + IQR) for each drug across N=24 independent donors
    data_list = [piv[d].values for d in drugs_order]
    bp = ax.boxplot(
        data_list, positions=x_pos, widths=0.48, patch_artist=True, showfliers=False,
        medianprops=dict(color="black", linewidth=1.8),
        whiskerprops=dict(color="#444444", linewidth=1.0),
        capprops=dict(color="#444444", linewidth=1.0),
        zorder=2,
    )
    for patch, col in zip(bp["boxes"], drug_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.3)

    # Overlay every single independent donor (N=24): grey circles = non-PAD (18), orange diamonds = PAD patients (6)
    first_nonpad, first_pad = True, True
    for did in piv.index:
        is_pad = status_map.get(did) == "PAD"
        vals = [piv.loc[did, d] for d in drugs_order]
        # Connect Cilostazol -> Pentoxifylline subtly for PAD patients to show within-patient pairing
        if is_pad:
            ax.plot([0, 1], [vals[0], vals[1]], color=C_PAD, alpha=0.38, lw=1.0, zorder=2)
        for j, v in enumerate(vals):
            jit = rng.uniform(-0.11, 0.11)
            if is_pad:
                ax.scatter(
                    x_pos[j] + jit, v, s=42, marker="D", color=C_PAD, edgecolor="black", lw=0.6, zorder=4,
                    label="Biopsy-proven PAD (N=6)" if first_pad else None,
                )
                first_pad = False
            else:
                ax.scatter(
                    x_pos[j] + jit, v, s=24, marker="o", color="#4A6FA5", alpha=0.65, edgecolor="white", lw=0.4, zorder=3,
                    label="Non-PAD human donors (N=18)" if first_nonpad else None,
                )
                first_nonpad = False

    ax.axhline(0, color="black", linewidth=0.8)
    # Clean paired Wilcoxon brackets
    def add_bracket(x1, x2, y, text):
        ax.plot([x1, x1, x2, x2], [y - 0.14, y, y, y - 0.14], color="#222222", lw=0.9)
        ax.text((x1 + x2) / 2, y + 0.06, text, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111111")

    add_bracket(0, 1, 4.18, "22/24 donors (p=1.1e-6)")
    add_bracket(0, 2, 4.82, "24/24 donors (p=1.2e-7)")
    add_bracket(0, 3, 5.46, "24/24 donors (p=1.2e-7)")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(drugs_order, fontsize=9)
    ax.set_ylabel("Pericyte/SMC Angiogenesis Score\n(1 Mean Score per Independent Donor)")
    ax.set_ylim(-1.15, 6.25)
    ax.set_title("B. Donor-Paired Screen at 0.5 uM (N=24 Donors)\n(Seeds Collapsed; Paired Wilcoxon)", pad=10)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", loc="lower right", fontsize=7.8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # ------------------------------------------------------------------
    # PANEL C: Paired Within-Donor Biphasic Window (0.5 uM vs. 5 uM, N=24)
    # ------------------------------------------------------------------
    ax = axes[2]
    cilo_sub = smc[smc["drug"] == "Cilostazol"]
    piv_ang = cilo_sub.pivot(index="donor_id", columns="conc", values="angiogenesis_paracrine_rw")
    piv_rib = cilo_sub.pivot(index="donor_id", columns="conc", values="ribosomal_translation_rw")

    # Left pair (x=0, 0.85): Angiogenesis 0.5 uM vs 5 uM
    # Right pair (x=1.85, 2.70): Ribosomal Score 0.5 uM vs 5 uM
    ax.axvspan(-0.35, 1.20, color="#E6F4EA", alpha=0.50, zorder=0)
    ax.axvspan(1.50, 3.05, color="#FCE8E6", alpha=0.45, zorder=0)

    for did in piv_ang.index:
        is_pad = status_map.get(did) == "PAD"
        col_l = C_PAD if is_pad else "#5B7C99"
        alp = 0.85 if is_pad else 0.32
        lw = 1.4 if is_pad else 0.8
        # Angiogenesis paired slope
        ax.plot([0.0, 0.85], [piv_ang.loc[did, "0.5 uM"], piv_ang.loc[did, "5 uM"]], color=col_l, alpha=alp, lw=lw, zorder=2)
        # Ribosomal paired slope
        ax.plot([1.85, 2.70], [piv_rib.loc[did, "0.5 uM"], piv_rib.loc[did, "5 uM"]], color=col_l, alpha=alp, lw=lw, zorder=2)

    # Bold median points & connecting lines
    med_ang = [piv_ang["0.5 uM"].median(), piv_ang["5 uM"].median()]
    med_rib = [piv_rib["0.5 uM"].median(), piv_rib["5 uM"].median()]
    ax.plot([0.0, 0.85], med_ang, marker="o", ms=8, lw=2.8, color=C_CILO, zorder=5, label="Median (All 24 Donors)")
    ax.plot([1.85, 2.70], med_rib, marker="s", ms=8, lw=2.8, color="#B23B00", zorder=5, label="Ribosomal Median (All 24)")
    # Dummy handle for PAD lines
    ax.plot([], [], color=C_PAD, lw=1.6, label="PAD Patients (N=6)")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.text(0.425, 4.75, "Angiogenesis Drops at 5 uM\n21/24 donors (p=3.0e-5)\nADM: 18/24 (p=0.00013)",
            ha="center", va="top", fontsize=8, fontweight="bold", color="#005A32",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#005A32", alpha=0.92, lw=0.7))
    ax.text(2.275, -10.3, "Severe Ribosomal Shutdown\n22/24 donors (p=1.1e-6)\n6/6 PAD (p=0.031)",
            ha="center", va="bottom", fontsize=8, fontweight="bold", color="#9E2A00",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#9E2A00", alpha=0.92, lw=0.7))

    ax.set_xticks([0.0, 0.85, 1.85, 2.70])
    ax.set_xticklabels(["0.5 uM\n(Angio)", "5 uM\n(Angio)", "0.5 uM\n(Ribo)", "5 uM\n(Ribo)"], fontsize=8.8)
    ax.set_ylabel("Donor-Level Paired Score (N=24)")
    ax.set_xlim(-0.35, 3.05)
    ax.set_ylim(-10.8, 5.2)
    ax.set_title("C. Biphasic Dose Window Paired Within Donors\n(0.5 uM Sustained Local vs. 5 uM High Bolus)", pad=10)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", loc="lower left", fontsize=7.6)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(
        "CellGemma In Silico Screen of Cilostazol Across 24 Independent Human Muscle Donors (v1.1 — Donor-Paired Analysis)",
        fontsize=12.8, fontweight="bold", y=0.955,
    )
    fig.text(
        0.5, 0.022,
        "Model: google/cellgemma-e4b (Tahoe decoder). Each point = 1 independent human donor (3 sampling seeds collapsed before two-sided paired Wilcoxon test). "
        "P-values reflect in silico prediction consistency across human baselines, not clinical efficacy. Wet-lab validation required.",
        ha="center", fontsize=8.3, style="italic", color="#444444",
    )

    fig.savefig(OUT_FIG, dpi=300)
    print(f"Saved v1.1.0 figure to {OUT_FIG.resolve()}")


if __name__ == "__main__":
    main()
