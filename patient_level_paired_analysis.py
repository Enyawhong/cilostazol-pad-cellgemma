"""v1.1.0 Patient-Level Paired Statistical Re-Analysis (Zero Seed Pseudoreplication).

Addresses peer review feedback on v1.0.0:
  - Merges paired technical libraries in GSE235143 into truly unique biological
    patients (n=1 per human subject).
  - Evaluates N=24 truly independent human skeletal muscle donors across 3 cohorts
    (6 biopsy-proven PAD patients + 6 non-PAD controls + 12 Ageing Atlas donors).
  - Collapses stochastic sampling seeds (3 seeds per donor x condition) to a SINGLE
    donor-level mean score BEFORE any statistical hypothesis test.
  - Runs two-sided paired Wilcoxon signed-rank tests across independent human
    donors (paired within each donor: Cilostazol 0.5 uM vs. Aspirin, Pentoxifylline,
    Milrinone, and Cilostazol 5 uM).

Note: Even donor-level paired p-values reflect in-silico prediction consistency
across independent human baseline transcriptomes—not observed clinical effects
in living patients. Wet-lab validation remains essential.
"""

from __future__ import annotations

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
    TAHOE_LIBSIZE_TARGET,
    compute_reversal_score,
)

# Configurable paths (defaults to local data/ directory for public reproducibility)
DATA_ROOT = Path(os.environ.get("PAD_DATA_DIR", "data"))
GSE235143_H5AD = Path(os.environ.get("GSE235143_H5AD", DATA_ROOT / "gse235143_annotated.h5ad"))
GSE233882_H5AD = Path(os.environ.get("GSE233882_H5AD", DATA_ROOT / "gse233882_annotated.h5ad"))
AGEING_H5AD = Path(os.environ.get("AGEING_H5AD", Path("data/human_muscle_endo_smc.h5ad")))
BULK_CPM = Path(os.environ.get("GSE120642_CPM", DATA_ROOT / "GSE120642_TMM_cpm.txt.gz"))
OUT_DIR = Path("outputs/v1_1_patient_paired")

N_SEEDS = 3
BATCH_SIZE = 24
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7


def pseudobulk_aligned(
    counts_mat, var_names, mask: np.ndarray, target_genes: list[str]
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
        vec = vec / tot * TAHOE_LIBSIZE_TARGET
    return np.log1p(vec).astype(np.float32)


def generate_batched(
    runner: CellGemmaRunner,
    prompts: list[str],
    batch_size: int = BATCH_SIZE,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
) -> list[str]:
    tok = runner.tokenizer
    tok.padding_side = "left"
    eot_id = tok.convert_tokens_to_ids("<turn|>")
    formatted = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts]

    outputs_text: list[str] = []
    n_batches = (len(formatted) + batch_size - 1) // batch_size
    t_start = time.perf_counter()

    for b in range(n_batches):
        chunk = formatted[b * batch_size : (b + 1) * batch_size]
        inputs = tok(
            chunk, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(runner.model.device)
        in_len = inputs["input_ids"].shape[1]
        torch.manual_seed(3100 + b)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = runner.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                pad_token_id=tok.pad_token_id,
                eos_token_id=[tok.eos_token_id, eot_id],
            )
        dt = time.perf_counter() - t0
        for i in range(len(chunk)):
            txt = tok.decode(out[i, in_len:], skip_special_tokens=True).strip()
            outputs_text.append(txt)
        elapsed = time.perf_counter() - t_start
        print(
            f"  Batch {b+1:2d}/{n_batches} ({len(chunk):2d} runs): {dt:.1f}s (total {elapsed:.1f}s)",
            flush=True,
        )
    return outputs_text


def score_single_run(
    up: list[str],
    down: list[str],
    lfc: np.ndarray,
    g2i: dict[str, int],
    smc_disease_sig: dict[str, float],
    ec_disease_sig: dict[str, float],
    ic_bulk_sig: dict[str, float],
    ctype: str,
) -> dict:
    up_rank = {g: r for r, g in enumerate(up)}
    dn_rank = {g: r for r, g in enumerate(down)}
    out = {"n_up": len(up), "n_down": len(down)}

    for pname in [
        "angiogenesis_paracrine",
        "vsmc_contractile",
        "vascular_inflammation",
        "apelin_pad_axis",
        "ribosomal_translation",
    ]:
        pgenes = GENE_PANELS[pname]
        hu = [g for g in pgenes if g in up_rank]
        hd = [g for g in pgenes if g in dn_rank]
        out[f"{pname}_rw"] = float(
            sum(1.0 / (1.0 + up_rank[g] / 25.0) for g in hu)
            - sum(1.0 / (1.0 + dn_rank[g] / 25.0) for g in hd)
        )

    ct_sig = smc_disease_sig if ctype == "Pericyte_SMC" else ec_disease_sig
    rev_ct, _, _, _ = compute_reversal_score(up, down, lfc, g2i, ct_sig)
    rev_ic, _, _, _ = compute_reversal_score(up, down, lfc, g2i, ic_bulk_sig)
    out["rev_pad_sc_rw"] = rev_ct
    out["rev_ic_bulk_rw"] = rev_ic
    out["has_VEGFA_up"] = 1.0 if "VEGFA" in up_rank else 0.0
    out["has_ADM_up"] = 1.0 if "ADM" in up_rank else 0.0
    return out


def paired_wilcoxon_summary(
    df_donor: pd.DataFrame,
    group_label: str,
    cell_type: str,
    metric: str,
    cond_a: tuple[str, str],
    cond_b: tuple[str, str],
) -> dict:
    """Compute exact two-sided paired Wilcoxon signed-rank test on 1 score per donor."""
    sub = df_donor[df_donor["cell_type"] == cell_type]
    a = sub[(sub["drug"] == cond_a[0]) & (sub["conc"] == cond_a[1])].set_index("donor_id")[metric]
    b = sub[(sub["drug"] == cond_b[0]) & (sub["conc"] == cond_b[1])].set_index("donor_id")[metric]
    common = a.index.intersection(b.index)
    va = a.loc[common].values
    vb = b.loc[common].values
    diffs = va - vb
    n = len(common)
    n_pos = int(np.sum(diffs > 0))
    n_neg = int(np.sum(diffs < 0))
    n_zero = int(np.sum(diffs == 0))

    if np.all(diffs == 0):
        pval = 1.0
    else:
        try:
            _, pval = stats.wilcoxon(va, vb, alternative="two-sided", zero_method="wilcox")
            pval = float(pval)
        except ValueError:
            pval = 1.0

    # Bootstrap 95% CI on median paired delta (10,000 resamples)
    rng = np.random.default_rng(42)
    boots = [float(np.median(rng.choice(diffs, size=n, replace=True))) for _ in range(5000)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])

    return {
        "group": group_label,
        "cell_type": cell_type,
        "n_donors": n,
        "cond_a": f"{cond_a[0]} {cond_a[1]}",
        "cond_b": f"{cond_b[0]} {cond_b[1]}",
        "metric": metric,
        "a_mean": round(float(np.mean(va)), 3),
        "a_median": round(float(np.median(va)), 3),
        "b_mean": round(float(np.mean(vb)), 3),
        "b_median": round(float(np.median(vb)), 3),
        "mean_paired_diff": round(float(np.mean(diffs)), 3),
        "median_paired_diff": round(float(np.median(diffs)), 3),
        "ci95_lo": round(float(ci_lo), 3),
        "ci95_hi": round(float(ci_hi), 3),
        "wins_a_gt_b": f"{n_pos}/{n}" + (f" ({n_zero} ties)" if n_zero else ""),
        "wilcoxon_p": round(pval, 6),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runner = CellGemmaRunner()
    decoder, mean_deltas = runner.load_decoder("tahoe")
    tahoe_genes = [g.upper() for g in runner.controls_all["tahoe"]["genes"]]
    g2i = {g: i for i, g in enumerate(tahoe_genes)}
    mean_vec = np.array([mean_deltas[g] for g in tahoe_genes], dtype=np.float32)

    profiles: dict[tuple[str, str], np.ndarray] = {}
    donor_meta: list[dict] = []

    # 1. Load GSE235143 and properly merge paired technical libraries into unique biological donors
    print("Loading GSE235143...", flush=True)
    ad1 = ad.read_h5ad(GSE235143_H5AD)
    patient_map = {
        "GSM7495917_Control": ("GSE235143_CTL_1", "CTL"),
        "GSM7495920_Control": ("GSE235143_CTL_2", "CTL"),
        "GSM7495921_Control": ("GSE235143_CTL_3", "CTL"),
        "GSM7495922_Control": ("GSE235143_CTL_3", "CTL"),
        "GSM7495925_Control": ("GSE235143_CTL_4", "CTL"),
        "GSM7495918_PAD": ("GSE235143_PAD_1", "PAD"),
        "GSM7495919_PAD": ("GSE235143_PAD_1", "PAD"),
        "GSM7495923_PAD": ("GSE235143_PAD_2", "PAD"),
        "GSM7495924_PAD": ("GSE235143_PAD_2", "PAD"),
        "GSM7495928_PAD": ("GSE235143_PAD_4", "PAD"),
        "GSM7495929_PAD": ("GSE235143_PAD_4", "PAD"),
    }
    ad1.obs["true_donor"] = ad1.obs["sample"].map(lambda s: patient_map.get(s, (None, None))[0])

    # Empirical GSE235143 pooled PAD vs CTL disease signatures
    smc_pad_pool = pseudobulk_aligned(
        ad1.layers["counts"], ad1.var_names,
        ((ad1.obs["cell_type"] == "Pericyte_SMC") & (ad1.obs["condition"] == "PAD")).values,
        tahoe_genes,
    )
    smc_ctl_pool = pseudobulk_aligned(
        ad1.layers["counts"], ad1.var_names,
        ((ad1.obs["cell_type"] == "Pericyte_SMC") & (ad1.obs["condition"] == "CTL")).values,
        tahoe_genes,
    )
    ec_pad_pool = pseudobulk_aligned(
        ad1.layers["counts"], ad1.var_names,
        ((ad1.obs["cell_type"] == "Endothelium") & (ad1.obs["condition"] == "PAD")).values,
        tahoe_genes,
    )
    ec_ctl_pool = pseudobulk_aligned(
        ad1.layers["counts"], ad1.var_names,
        ((ad1.obs["cell_type"] == "Endothelium") & (ad1.obs["condition"] == "CTL")).values,
        tahoe_genes,
    )
    smc_disease_sig = {
        tahoe_genes[i]: float(smc_pad_pool[i] - smc_ctl_pool[i])
        for i in range(len(tahoe_genes))
        if abs(smc_pad_pool[i] - smc_ctl_pool[i]) >= 0.02
    }
    ec_disease_sig = {
        tahoe_genes[i]: float(ec_pad_pool[i] - ec_ctl_pool[i])
        for i in range(len(tahoe_genes))
        if abs(ec_pad_pool[i] - ec_ctl_pool[i]) >= 0.02
    }

    for donor_id, cond in sorted(set(patient_map.values())):
        # Pericyte_SMC for all 7 donors
        m_smc = ((ad1.obs["true_donor"] == donor_id) & (ad1.obs["cell_type"] == "Pericyte_SMC")).values
        v_smc = pseudobulk_aligned(ad1.layers["counts"], ad1.var_names, m_smc, tahoe_genes)
        profiles[(donor_id, "Pericyte_SMC")] = v_smc
        donor_meta.append({
            "donor_id": donor_id, "cohort": "GSE235143", "disease_status": cond,
            "cell_type": "Pericyte_SMC", "n_cells": int(m_smc.sum()),
            "base_PDE3A": round(float(v_smc[g2i["PDE3A"]]), 4),
            "base_VEGFA": round(float(v_smc[g2i["VEGFA"]]), 4),
            "base_ATF3": round(float(v_smc[g2i["ATF3"]]), 4),
        })
        if cond == "PAD":
            m_ec = ((ad1.obs["true_donor"] == donor_id) & (ad1.obs["cell_type"] == "Endothelium")).values
            v_ec = pseudobulk_aligned(ad1.layers["counts"], ad1.var_names, m_ec, tahoe_genes)
            profiles[(donor_id, "Endothelial")] = v_ec
            donor_meta.append({
                "donor_id": donor_id, "cohort": "GSE235143", "disease_status": cond,
                "cell_type": "Endothelial", "n_cells": int(m_ec.sum()),
                "base_PDE3A": round(float(v_ec[g2i["PDE3A"]]), 4),
                "base_VEGFA": round(float(v_ec[g2i["VEGFA"]]), 4),
                "base_ATF3": round(float(v_ec[g2i["ATF3"]]), 4),
            })

    # 2. Load GSE233882 (3 PAD + 2 nonPAD independent donors)
    print("Loading GSE233882...", flush=True)
    ad2 = ad.read_h5ad(GSE233882_H5AD)
    for lib in sorted(ad2.obs["library"].unique()):
        cond = "PAD" if "_PAD" in lib else "CTL"
        donor_id = f"GSE233882_{lib.split('_')[1]}"
        m_smc = ((ad2.obs["library"] == lib) & (ad2.obs["cell_type"] == "Pericyte_SMC")).values
        v_smc = pseudobulk_aligned(ad2.layers["counts"], ad2.var_names, m_smc, tahoe_genes)
        profiles[(donor_id, "Pericyte_SMC")] = v_smc
        donor_meta.append({
            "donor_id": donor_id, "cohort": "GSE233882", "disease_status": cond,
            "cell_type": "Pericyte_SMC", "n_cells": int(m_smc.sum()),
            "base_PDE3A": round(float(v_smc[g2i["PDE3A"]]), 4),
            "base_VEGFA": round(float(v_smc[g2i["VEGFA"]]), 4),
            "base_ATF3": round(float(v_smc[g2i["ATF3"]]), 4),
        })
        if cond == "PAD":
            m_ec = ((ad2.obs["library"] == lib) & (ad2.obs["cell_type"] == "Endothelial")).values
            v_ec = pseudobulk_aligned(ad2.layers["counts"], ad2.var_names, m_ec, tahoe_genes)
            profiles[(donor_id, "Endothelial")] = v_ec
            donor_meta.append({
                "donor_id": donor_id, "cohort": "GSE233882", "disease_status": cond,
                "cell_type": "Endothelial", "n_cells": int(m_ec.sum()),
                "base_PDE3A": round(float(v_ec[g2i["PDE3A"]]), 4),
                "base_VEGFA": round(float(v_ec[g2i["VEGFA"]]), 4),
                "base_ATF3": round(float(v_ec[g2i["ATF3"]]), 4),
            })

    # 3. Load Human Skeletal Muscle Ageing Atlas (12 independent human donors; SMC + Pericyte combined)
    print("Loading Human Skeletal Muscle Ageing Atlas...", flush=True)
    ad3 = ad.read_h5ad(AGEING_H5AD)
    raw3 = ad3.raw.to_adata()
    sym_map3 = ad3.var["SYMBOL"].astype(str).to_dict()
    var_names3 = [sym_map3.get(idx, idx) for idx in raw3.var_names]
    for did in sorted(ad3.obs["donor_id"].unique()):
        age = str(ad3.obs.loc[ad3.obs["donor_id"] == did, "Age_group"].iloc[0])
        donor_id = f"Ageing_{did}_{age}"
        m_smc = (
            (ad3.obs["donor_id"] == did)
            & (ad3.obs["annotation_level1"].isin(["SMC", "Pericyte"]))
        ).values
        v_smc = pseudobulk_aligned(raw3.X, var_names3, m_smc, tahoe_genes)
        profiles[(donor_id, "Pericyte_SMC")] = v_smc
        donor_meta.append({
            "donor_id": donor_id, "cohort": "AgeingAtlas", "disease_status": "Healthy",
            "cell_type": "Pericyte_SMC", "n_cells": int(m_smc.sum()),
            "base_PDE3A": round(float(v_smc[g2i["PDE3A"]]), 4),
            "base_VEGFA": round(float(v_smc[g2i["VEGFA"]]), 4),
            "base_ATF3": round(float(v_smc[g2i["ATF3"]]), 4),
        })

    # Load bulk GSE120642 IC vs HA signature
    bulk = pd.read_csv(BULK_CPM, sep="\t")
    ha_cols = [c for c in bulk.columns if c.startswith("HA-")]
    ic_cols = [c for c in bulk.columns if c.startswith("IC-")]
    ha_mean = np.log2(bulk[ha_cols].mean(axis=1).values + 1.0)
    ic_mean = np.log2(bulk[ic_cols].mean(axis=1).values + 1.0)
    bulk_syms = bulk["Gene_symbol"].astype(str).str.upper().values
    ic_bulk_sig = {
        bulk_syms[i]: float(ic_mean[i] - ha_mean[i])
        for i in range(len(bulk_syms))
        if bulk_syms[i] in g2i and abs(ic_mean[i] - ha_mean[i]) >= 0.25
    }

    meta_df = pd.DataFrame(donor_meta)
    meta_df.to_csv(OUT_DIR / "donor_roster.csv", index=False)
    smc_donors = meta_df[meta_df["cell_type"] == "Pericyte_SMC"]["donor_id"].tolist()
    pad_ec_donors = meta_df[meta_df["cell_type"] == "Endothelial"]["donor_id"].tolist()
    print(
        f"Roster ready: {len(smc_donors)} independent Pericyte_SMC donors "
        f"({sum(meta_df[meta_df['cell_type']=='Pericyte_SMC']['disease_status']=='PAD')} PAD), "
        f"{len(pad_ec_donors)} independent PAD Endothelial donors.",
        flush=True,
    )

    # Build GPU jobs
    jobs: list[dict] = []
    smc_conds = [
        ("Cilostazol", "0.5 uM"),
        ("Pentoxifylline", "0.5 uM"),
        ("Aspirin", "0.5 uM"),
        ("Milrinone", "0.5 uM"),
        ("Cilostazol", "5 uM"),
    ]
    for did in smc_donors:
        ctrl = profiles[(did, "Pericyte_SMC")]
        baseline = np.maximum(0.0, ctrl + mean_vec)
        for drug, conc in smc_conds:
            pert = runner.format_drug_perturbation(drug, DRUGS[drug], conc)
            prompt = build_prompt(pert, tahoe_genes, ctrl, baseline)
            for seed in range(N_SEEDS):
                jobs.append({
                    "donor_id": did, "cell_type": "Pericyte_SMC",
                    "drug": drug, "conc": conc, "seed": seed, "prompt": prompt,
                })

    ec_conds = [
        ("Cilostazol", "0.5 uM"),
        ("Pentoxifylline", "0.5 uM"),
        ("Aspirin", "0.5 uM"),
    ]
    for did in pad_ec_donors:
        ctrl = profiles[(did, "Endothelial")]
        baseline = np.maximum(0.0, ctrl + mean_vec)
        for drug, conc in ec_conds:
            pert = runner.format_drug_perturbation(drug, DRUGS[drug], conc)
            prompt = build_prompt(pert, tahoe_genes, ctrl, baseline)
            for seed in range(N_SEEDS):
                jobs.append({
                    "donor_id": did, "cell_type": "Endothelial",
                    "drug": drug, "conc": conc, "seed": seed, "prompt": prompt,
                })

    print(f"Running {len(jobs)} total GPU inferences ({N_SEEDS} seeds collapsed per donor)...", flush=True)
    _ = runner.model
    texts = generate_batched(runner, [j["prompt"] for j in jobs], batch_size=BATCH_SIZE)

    seed_rows = []
    for job, txt in zip(jobs, texts):
        ctrl = profiles[(job["donor_id"], job["cell_type"])]
        baseline = np.maximum(0.0, ctrl + mean_vec)
        up, down, _, pred_lfc = runner.reconstruct(txt, tahoe_genes, ctrl, baseline, decoder)
        sc = score_single_run(
            up, down, pred_lfc, g2i, smc_disease_sig, ec_disease_sig, ic_bulk_sig, job["cell_type"]
        )
        seed_rows.append({
            "donor_id": job["donor_id"],
            "cell_type": job["cell_type"],
            "drug": job["drug"],
            "conc": job["conc"],
            "seed": job["seed"],
            **sc,
        })

    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(OUT_DIR / "all_seed_runs.csv", index=False)

    # COLLAPSE SEEDS TO 1 OBSERVATION PER INDEPENDENT DONOR BEFORE ANY STATISTICAL TEST
    metric_cols = [
        "angiogenesis_paracrine_rw",
        "vsmc_contractile_rw",
        "vascular_inflammation_rw",
        "apelin_pad_axis_rw",
        "ribosomal_translation_rw",
        "rev_pad_sc_rw",
        "rev_ic_bulk_rw",
        "has_VEGFA_up",
        "has_ADM_up",
    ]
    donor_df = (
        seed_df.groupby(["donor_id", "cell_type", "drug", "conc"], as_index=False)[metric_cols]
        .mean()
        .merge(meta_df, on=["donor_id", "cell_type"], how="left")
    )
    donor_df.to_csv(OUT_DIR / "donor_level_collapsed_scores.csv", index=False)

    # Compute true subject-level paired Wilcoxon signed-rank tests
    stat_rows = []
    smc_pairs = [
        (("Cilostazol", "0.5 uM"), ("Aspirin", "0.5 uM")),
        (("Cilostazol", "0.5 uM"), ("Pentoxifylline", "0.5 uM")),
        (("Cilostazol", "0.5 uM"), ("Milrinone", "0.5 uM")),
        (("Cilostazol", "0.5 uM"), ("Cilostazol", "5 uM")),
    ]
    # Group 1: ALL 24 truly independent human donors
    for ca, cb in smc_pairs:
        for m in metric_cols:
            stat_rows.append(
                paired_wilcoxon_summary(donor_df, "All_24_Donors", "Pericyte_SMC", m, ca, cb)
            )
    # Group 2: Biopsy-proven PAD patients ONLY (N=6 truly independent PAD patients)
    pad_only = donor_df[donor_df["disease_status"] == "PAD"]
    for ca, cb in smc_pairs:
        for m in metric_cols:
            stat_rows.append(
                paired_wilcoxon_summary(pad_only, "PAD_Only_6_Patients", "Pericyte_SMC", m, ca, cb)
            )
    # Group 3: Biopsy-proven PAD patients Endothelial (N=6)
    for ca, cb in [
        (("Cilostazol", "0.5 uM"), ("Aspirin", "0.5 uM")),
        (("Cilostazol", "0.5 uM"), ("Pentoxifylline", "0.5 uM")),
    ]:
        for m in ["angiogenesis_paracrine_rw", "vascular_inflammation_rw", "apelin_pad_axis_rw", "rev_pad_sc_rw", "has_VEGFA_up"]:
            stat_rows.append(
                paired_wilcoxon_summary(pad_only, "PAD_Only_6_Patients", "Endothelial", m, ca, cb)
            )

    stats_df = pd.DataFrame(stat_rows)
    stats_df.to_csv(OUT_DIR / "paired_donor_wilcoxon_stats.csv", index=False)
    print(f"\nDone! Saved patient-level paired results to {OUT_DIR.resolve()}", flush=True)


if __name__ == "__main__":
    main()
