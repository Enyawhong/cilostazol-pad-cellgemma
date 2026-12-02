"""Bulletproofing sanity checks before publishing:
  1. Independent human PAD cohort replication (GSE233882):
     - Empirical PDE3A / PDE3B / SLC29A1 / VEGFA / ADM / EPAS1 / KDR check
     - Cilostazol vs. Pentoxifylline vs. Aspirin (0.05 & 0.5 uM, N=5 reps)
       on GSE233882 PAD Pericyte_SMC and PAD Endothelial cells
  2. Target-mechanism phenocopy check (GSE235143 PAD Pericyte_SMC):
     - Genetic knockdown of PDE3A, PDE3B, and SLC29A1 (ENT1) (N=5 reps each)
     - Compare angiogenic/contractile/disease-reversal scores and gene overlap
       against strictly Cilostazol-specific PAD Pericyte_SMC genes.
"""

from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import time

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats
import torch

from cellgemma import CellGemmaRunner, build_prompt
from pad_cilostazol_killtest import (
    DRUGS,
    GENE_PANELS,
    PAD_H5AD,
    TAHOE_LIBSIZE_TARGET,
    compute_reversal_score,
    generate_batched,
)

DATA_ROOT = Path(os.environ.get("PAD_DATA_DIR", "data"))
GSE233882_H5AD = DATA_ROOT / "gse233882_annotated.h5ad"
KILLTEST_DIR = Path("outputs/pad_killtest")
OUT_DIR = Path("outputs/pad_sanity_check")


def pseudobulk_aligned(
    counts_mat, var_names, mask: np.ndarray, target_genes: list[str], libsize: float
) -> np.ndarray:
    syms = np.array([str(g).upper() for g in var_names])
    sym_to_cols: dict[str, list[int]] = {}
    for i, s in enumerate(syms):
        sym_to_cols.setdefault(s, []).append(i)
    raw_sum = np.asarray(counts_mat[mask].sum(axis=0)).ravel().astype(np.float64)
    vec = np.zeros(len(target_genes), dtype=np.float64)
    for j, g in enumerate(target_genes):
        cols = sym_to_cols.get(g)
        if cols:
            vec[j] = raw_sum[cols].sum()
    tot = vec.sum()
    if tot > 0:
        vec = vec / tot * libsize
    return np.log1p(vec).astype(np.float32)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runner = CellGemmaRunner()
    tahoe_dec, tahoe_md = runner.load_decoder("tahoe")
    tahoe_genes = [g.upper() for g in runner.controls_all["tahoe"]["genes"]]
    t_g2i = {g: i for i, g in enumerate(tahoe_genes)}
    t_mean = np.array([tahoe_md[g] for g in tahoe_genes], dtype=np.float32)

    k562_dec, k562_md = runner.load_decoder("k562")
    k562_genes = [g.upper() for g in runner.controls_all["k562"]["genes"]]
    k_g2i = {g: i for i, g in enumerate(k562_genes)}
    k_mean = np.array([k562_md[g] for g in k562_genes], dtype=np.float32)

    # 1. Inspect GSE233882 empirical baseline
    print("Loading GSE233882...", flush=True)
    ad2 = ad.read_h5ad(GSE233882_H5AD)
    print(
        ad2.obs.groupby(["condition", "cell_type"], observed=True)
        .size()
        .unstack(fill_value=0)[["Endothelial", "Pericyte_SMC", "Satellite", "Macrophage", "FAP"]]
        .to_string(),
        flush=True,
    )

    markers = [
        "PDE3A", "PDE3B", "SLC29A1", "VEGFA", "ADM", "EPAS1", "KDR",
        "APLNR", "KLF2", "KLF5", "ATF3", "CCL2", "ACTA2", "MYH11",
    ]
    gse2_profiles: dict[str, np.ndarray] = {}
    base_rows = []
    for ctype in ["Pericyte_SMC", "Endothelial", "Satellite"]:
        for cond in ["nonPAD", "PAD"]:
            mask = ((ad2.obs["cell_type"] == ctype) & (ad2.obs["condition"] == cond)).values
            vec = pseudobulk_aligned(
                ad2.layers["counts"], ad2.var_names, mask, tahoe_genes, TAHOE_LIBSIZE_TARGET
            )
            gse2_profiles[f"{cond}_{ctype}"] = vec
            row = {"cohort": "GSE233882", "cell_type": ctype, "condition": cond, "n_cells": int(mask.sum())}
            for m in markers:
                row[m] = round(float(vec[t_g2i[m]]), 4) if m in t_g2i else -1.0
            base_rows.append(row)
    base_df = pd.DataFrame(base_rows)
    base_df.to_csv(OUT_DIR / "gse233882_baseline_markers.csv", index=False)
    print("\n=== GSE233882 Empirical Baseline (Tahoe 1543 log1p scale) ===", flush=True)
    print(base_df.to_string(index=False), flush=True)

    # Compute GSE233882 empirical PAD vs nonPAD disease signatures
    gse2_sigs = {}
    for ctype in ["Pericyte_SMC", "Endothelial"]:
        diff = gse2_profiles[f"PAD_{ctype}"] - gse2_profiles[f"nonPAD_{ctype}"]
        gse2_sigs[ctype] = {
            tahoe_genes[i]: float(diff[i])
            for i in range(len(tahoe_genes))
            if abs(diff[i]) >= 0.02
        }
        print(f"GSE233882 {ctype} disease signature: {len(gse2_sigs[ctype])} genes", flush=True)

    # Also load GSE235143 PAD Pericyte_SMC for genetic knockdown phenocopy check
    print("\nLoading GSE235143 PAD Pericyte_SMC for genetic KD phenocopy...", flush=True)
    ad1 = ad.read_h5ad(PAD_H5AD)
    pad_smc_mask = ((ad1.obs["cell_type"] == "Pericyte_SMC") & (ad1.obs["condition"] == "PAD")).values
    ctl_smc_mask = ((ad1.obs["cell_type"] == "Pericyte_SMC") & (ad1.obs["condition"] == "CTL")).values
    # Build GSE235143 PAD Pericyte_SMC on K562 scale (12142.0) for CRISPR KD prompts
    pad_smc_k562 = pseudobulk_aligned(ad1.layers["counts"], ad1.var_names, pad_smc_mask, k562_genes, 12142.0)
    ctl_smc_k562 = pseudobulk_aligned(ad1.layers["counts"], ad1.var_names, ctl_smc_mask, k562_genes, 12142.0)
    gse1_smc_sig_k = {
        k562_genes[i]: float(pad_smc_k562[i] - ctl_smc_k562[i])
        for i in range(len(k562_genes))
        if abs(pad_smc_k562[i] - ctl_smc_k562[i]) >= 0.05
    }
    # Also compute GSE235143 Pericyte_SMC disease sig on Tahoe genes for cross-cohort reversal
    pad_smc_t = pseudobulk_aligned(ad1.layers["counts"], ad1.var_names, pad_smc_mask, tahoe_genes, TAHOE_LIBSIZE_TARGET)
    ctl_smc_t = pseudobulk_aligned(ad1.layers["counts"], ad1.var_names, ctl_smc_mask, tahoe_genes, TAHOE_LIBSIZE_TARGET)
    gse1_smc_sig_t = {
        tahoe_genes[i]: float(pad_smc_t[i] - ctl_smc_t[i])
        for i in range(len(tahoe_genes))
        if abs(pad_smc_t[i] - ctl_smc_t[i]) >= 0.02
    }

    # Build jobs:
    # Check 1: GSE233882 PAD Pericyte_SMC & Endothelial x 3 drugs x 2 doses x 5 reps = 60 runs
    jobs = []
    for ctype in ["Pericyte_SMC", "Endothelial"]:
        ctrl = gse2_profiles[f"PAD_{ctype}"]
        baseline = np.maximum(0.0, ctrl + t_mean)
        for conc in ["0.05 uM", "0.5 uM"]:
            for drug in ["Cilostazol", "Pentoxifylline", "Aspirin"]:
                pert = runner.format_drug_perturbation(drug, DRUGS[drug], conc)
                prompt = build_prompt(pert, tahoe_genes, ctrl, baseline)
                for rep in range(5):
                    jobs.append(
                        {
                            "check": "gse233882_rep",
                            "cell_type": ctype,
                            "pert_name": drug,
                            "conc": conc,
                            "rep": rep,
                            "decoder_kind": "tahoe",
                            "prompt": prompt,
                        }
                    )

    # Check 2: Genetic KD of PDE3A, PDE3B, SLC29A1 on GSE235143 PAD Pericyte_SMC (N=5 reps = 15 runs)
    base_k = np.maximum(0.0, pad_smc_k562 + k_mean)
    for gene in ["PDE3A", "PDE3B", "SLC29A1"]:
        pert = runner.format_gene_knockdown(gene)
        prompt = build_prompt(pert, k562_genes, pad_smc_k562, base_k)
        for rep in range(5):
            jobs.append(
                {
                    "check": "genetic_kd",
                    "cell_type": "Pericyte_SMC",
                    "pert_name": f"{gene}_KD",
                    "conc": "CRISPR_KD",
                    "rep": rep,
                    "decoder_kind": "k562",
                    "prompt": prompt,
                }
            )

    print(f"\nRunning {len(jobs)} sanity-check GPU inferences...", flush=True)
    _ = runner.model
    texts = generate_batched(runner, [j["prompt"] for j in jobs], batch_size=16, max_new_tokens=512)

    # Load strictly cilostazol-specific genes from GSE235143 kill-test for phenocopy comparison
    spec_df = pd.read_csv(KILLTEST_DIR / "partA_cilostazol_specific_genes.csv")
    cilo_spec_005_up = set(str(spec_df.iloc[0]["spec_up_genes"]).split(",")) - {"", "nan"}
    cilo_spec_050_up = set(str(spec_df.iloc[1]["spec_up_genes"]).split(",")) - {"", "nan"}
    cilo_spec_union_up = cilo_spec_005_up | cilo_spec_050_up

    rows = []
    cond_up: dict[tuple, Counter] = {}
    cond_dn: dict[tuple, Counter] = {}

    for job, txt in zip(jobs, texts):
        if job["decoder_kind"] == "tahoe":
            ctrl = gse2_profiles[f"PAD_{job['cell_type']}"]
            baseline = np.maximum(0.0, ctrl + t_mean)
            up, down, _, lfc = runner.reconstruct(txt, tahoe_genes, ctrl, baseline, tahoe_dec)
            g2i = t_g2i
            rev_own, _, _, _ = compute_reversal_score(up, down, lfc, g2i, gse2_sigs[job["cell_type"]])
            rev_gse1, _, _, _ = (
                compute_reversal_score(up, down, lfc, g2i, gse1_smc_sig_t)
                if job["cell_type"] == "Pericyte_SMC"
                else (0.0, 0.0, 0, 0)
            )
        else:
            up, down, _, lfc = runner.reconstruct(txt, k562_genes, pad_smc_k562, base_k, k562_dec)
            g2i = k_g2i
            rev_own, _, _, _ = compute_reversal_score(up, down, lfc, g2i, gse1_smc_sig_k)
            rev_gse1 = rev_own

        up_rank = {g: r for r, g in enumerate(up)}
        dn_rank = {g: r for r, g in enumerate(down)}
        scores = {}
        for pname in ["angiogenesis_paracrine", "vsmc_contractile", "vascular_inflammation", "apelin_pad_axis"]:
            pg = GENE_PANELS[pname]
            hu = [g for g in pg if g in up_rank]
            hd = [g for g in pg if g in dn_rank]
            scores[f"{pname}_rw"] = float(
                sum(1.0 / (1.0 + up_rank[g] / 25.0) for g in hu)
                - sum(1.0 / (1.0 + dn_rank[g] / 25.0) for g in hd)
            )
            scores[f"{pname}_up"] = ",".join(hu)

        key = (job["check"], job["cell_type"], job["pert_name"], job["conc"])
        cond_up.setdefault(key, Counter()).update(set(up))
        cond_dn.setdefault(key, Counter()).update(set(down))

        rows.append(
            {
                "check": job["check"],
                "cell_type": job["cell_type"],
                "pert_name": job["pert_name"],
                "conc": job["conc"],
                "rep": job["rep"],
                "rev_own_rw": round(rev_own, 3),
                "rev_gse235143_rw": round(rev_gse1, 3),
                **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in scores.items()},
                "ov_cilo_spec_up": len(set(up) & cilo_spec_union_up),
                "top10_up": ",".join(up[:10]),
                "top10_dn": ",".join(down[:10]),
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "sanity_check_runs.csv", index=False)

    # Print Check 1 summary & MWU p-values for GSE233882
    print("\n=== CHECK 1: GSE233882 REPLICATION SUMMARY (N=5 mean) ===", flush=True)
    c1 = res_df[res_df["check"] == "gse233882_rep"]
    num_cols = ["angiogenesis_paracrine_rw", "vsmc_contractile_rw", "apelin_pad_axis_rw", "rev_own_rw", "rev_gse235143_rw"]
    print(c1.groupby(["cell_type", "conc", "pert_name"], as_index=False)[num_cols].mean().round(3).to_string(index=False), flush=True)

    print("\n=== CHECK 1: GSE233882 MWU STATS (Cilostazol vs Aspirin & Pentoxifylline) ===", flush=True)
    stat_rows = []
    for ctype in ["Pericyte_SMC", "Endothelial"]:
        for conc in ["0.05 uM", "0.5 uM"]:
            x_df = c1[(c1["cell_type"] == ctype) & (c1["conc"] == conc) & (c1["pert_name"] == "Cilostazol")]
            for comp in ["Aspirin", "Pentoxifylline"]:
                y_df = c1[(c1["cell_type"] == ctype) & (c1["conc"] == conc) & (c1["pert_name"] == comp)]
                for m in num_cols:
                    _, p = stats.mannwhitneyu(x_df[m], y_df[m], alternative="two-sided")
                    stat_rows.append(
                        {
                            "cell_type": ctype, "conc": conc, "comp": comp, "metric": m,
                            "cilo": round(float(x_df[m].mean()), 3),
                            "other": round(float(y_df[m].mean()), 3),
                            "p": round(float(p), 4),
                        }
                    )
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(OUT_DIR / "gse233882_stats.csv", index=False)
    print(stat_df[stat_df["p"] <= 0.10].to_string(index=False), flush=True)

    # Print Check 2 summary: PDE3A vs PDE3B vs SLC29A1 KD phenocopy
    print("\n=== CHECK 2: GENETIC KNOCKDOWN PHENOCOPY ON GSE235143 PAD Pericyte_SMC (N=5) ===", flush=True)
    c2 = res_df[res_df["check"] == "genetic_kd"]
    print(c2.groupby("pert_name", as_index=False)[["angiogenesis_paracrine_rw", "vsmc_contractile_rw", "vascular_inflammation_rw", "rev_own_rw", "ov_cilo_spec_up"]].mean().round(3).to_string(index=False), flush=True)
    for gene in ["PDE3A", "PDE3B", "SLC29A1"]:
        key = ("genetic_kd", "Pericyte_SMC", f"{gene}_KD", "CRISPR_KD")
        cu = [g for g, cnt in cond_up[key].most_common() if cnt >= 3]
        cd = [g for g, cnt in cond_dn[key].most_common() if cnt >= 3]
        ov = sorted(set(cu) & cilo_spec_union_up)
        ang = [g for g in cu if g in set(GENE_PANELS["angiogenesis_paracrine"])]
        print(f"  {gene}_KD (>=3/5 reps): n_up={len(cu)}, n_dn={len(cd)} | angio_up={ang} | overlap_with_cilo_spec_up={ov}")
        print(f"    top_up: {','.join(cu[:20])}")
        print(f"    top_dn: {','.join(cd[:20])}")


if __name__ == "__main__":
    main()
