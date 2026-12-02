"""Controlled PAD Patient + Inferelator GRN Kill-Test for Cilostazol.

Uses real human PAD claudication vs. non-PAD control gastrocnemius biopsies
(GSE235143, 106,257 cells), bulk claudication transcriptomics (GSE120642),
and Inferelator PAD gene regulatory networks to rigorously test:
  1. Control-subtracted specificity: Cilostazol vs. Pentoxifylline, Aspirin, Milrinone
     strictly on Tahoe-native dose tiers (0.05, 0.5, 5 uM) with N=5 replicates.
  2. Empirical PAD disease reversal (GSE235143 Pericyte_SMC/EC & GSE120642 IC vs HA).
  3. Individual PAD patient stratification at systemic (0.05 uM) vs. local (5 uM) doses.
  4. Inferelator PAD GRN regulator overlay on strictly cilostazol-specific genes.
"""

from __future__ import annotations

from collections import Counter
import glob
import json
import os
from pathlib import Path
import time

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats
import torch

from cellgemma import CellGemmaRunner, build_prompt

DATA_ROOT = Path(os.environ.get("PAD_DATA_DIR", "data"))
PAD_H5AD = DATA_ROOT / "gse235143_annotated.h5ad"
PAD_DE_CSV = DATA_ROOT / "REPL_DE_pseudobulk.csv"
BULK_CPM = DATA_ROOT / "GSE120642_TMM_cpm.txt.gz"
INF_BULK_NET = DATA_ROOT / "inferelator_bulk_network.tsv.gz"
INF_TARGETED_DIR = DATA_ROOT / "inferelator_targeted"
OUT_DIR = Path("outputs/pad_killtest")

DRUGS = {
    "Cilostazol": "O=C1CCc2c(N1)ccc(c2)OCCCCc1nnnn1C1CCCCC1",
    "Pentoxifylline": "CN1C=NC2=C1C(=O)N(CCCCC(=O)C)C(=O)N2C",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Milrinone": "Cc1[nH]c(=O)c(C#N)cc1-c1ccncc1",
}

NATIVE_DOSES = ["0.05 uM", "0.5 uM", "5 uM"]

GENE_PANELS = {
    "angiogenesis_paracrine": [
        "VEGFA", "VEGFB", "PGF", "KDR", "FLT1", "NRP1", "ANGPT2", "DLL4",
        "NOTCH1", "CXCR4", "PFKFB3", "ESM1", "APLN", "APLNR", "TIE1", "TEK",
        "HIF1A", "EPAS1", "ADM", "PLOD2", "STC1", "EGLN1", "EGLN3", "MMP2",
        "MMP14", "ITGB1", "ITGAV", "ITGB5", "SHB", "HGF", "FGF2", "PDGFB",
        "ENG", "ACVRL1", "PGK1", "LDHA", "BNIP3", "ERO1A", "HK2", "GPI",
    ],
    "arteriogenesis_vasoprotection": [
        "NOS3", "KLF2", "KLF4", "HMOX1", "THBD", "PROCR", "TEK", "GJA4",
        "GJA5", "EFNB2", "SOX17", "HEY1", "HEY2", "BMP4", "TGFB1", "PDGFB",
        "AQP1", "EDN1", "PTGIS",
    ],
    "camp_pka_signaling": [
        "AKAP12", "NR4A1", "NR4A2", "NR4A3", "FOS", "FOSB", "JUNB", "DUSP1",
        "CREM", "PDE4B", "PDE4D", "PDE3A", "PDE3B", "PRKAR1A", "PRKAR2B",
        "RAPGEF3", "AREG", "STC1", "ADM", "RGS2", "SIK1", "PER1", "CEBPB",
    ],
    "vascular_inflammation": [
        "CCL2", "CXCL8", "IL6", "IL1B", "TNF", "VCAM1", "ICAM1", "SELE",
        "NFKBIA", "NFKB1", "PTGS2", "TNFAIP3", "CXCL1", "CXCL2", "ATF3",
        "TXNIP", "SERPINE1", "SOD2", "STAT1",
    ],
    "vsmc_contractile": [
        "ACTA2", "MYH11", "TAGLN", "CNN1", "TPM1", "TPM2", "MYL9", "CALD1",
        "LMOD1", "MYOCD", "SMTN", "RAMP1", "DES", "PLN", "MYH9",
    ],
    "apelin_pad_axis": [
        "APLN", "APLNR", "KLF2", "KLF5", "ERG", "ETS1", "FLI1", "KDR",
        "VEGFA", "EPAS1", "ADM", "CCL2", "CXCL10", "ATF3", "SMAD3",
    ],
    "ribosomal_translation": [
        "RPLP0", "RPLP1", "RPL3", "RPL10", "RPL12", "RPL13", "RPL21", "RPL23",
        "RPL28", "RPL31", "RPL34", "RPL37", "RPL41", "RPS2", "RPS8", "RPS12",
        "RPS18", "RPS20", "RPS24", "RPS27", "RPS27A", "EIF1", "EEF1A1", "TPT1",
    ],
}

TAHOE_LIBSIZE_TARGET = 1543.0
MAX_NEW_TOKENS = 512
BATCH_SIZE = 16
TEMPERATURE = 0.7


def build_pad_profiles_and_disease_sigs(
    adata: ad.AnnData, tahoe_genes: list[str]
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, dict[str, float]]]:
    """Build Tahoe-aligned pseudobulk profiles & empirical PAD vs CTL disease logFCs."""
    syms = np.array([str(g).upper() for g in adata.var_names])
    sym_to_cols: dict[str, list[int]] = {}
    for i, s in enumerate(syms):
        sym_to_cols.setdefault(s, []).append(i)

    matched = sum(1 for g in tahoe_genes if g in sym_to_cols)
    print(f"Matched {matched}/{len(tahoe_genes)} Tahoe genes in GSE235143.", flush=True)
    counts_mat = adata.layers["counts"]

    def make_profile(mask: np.ndarray) -> np.ndarray:
        raw_sum = np.asarray(counts_mat[mask].sum(axis=0)).ravel().astype(np.float64)
        vec = np.zeros(len(tahoe_genes), dtype=np.float64)
        for j, g in enumerate(tahoe_genes):
            cols = sym_to_cols.get(g)
            if cols:
                vec[j] = raw_sum[cols].sum()
        total = vec.sum()
        if total > 0:
            vec = vec / total * TAHOE_LIBSIZE_TARGET
        return np.log1p(vec).astype(np.float32)

    profiles: dict[str, np.ndarray] = {}
    meta_rows = []
    g2i = {g: i for i, g in enumerate(tahoe_genes)}
    key_markers = [
        "PDE3A", "PDE3B", "VEGFA", "ADM", "EPAS1", "KDR", "NOS3", "KLF2",
        "KLF5", "ATF3", "CCL2", "APLNR", "ACTA2", "MYH11", "SMAD3", "HIF1A",
    ]

    def register(name: str, mask: np.ndarray, kind: str, sample: str, cond: str, ctype: str):
        n = int(mask.sum())
        vec = make_profile(mask)
        profiles[name] = vec
        row = {
            "profile": name, "kind": kind, "sample": sample,
            "condition": cond, "cell_type": ctype, "n_cells": n,
        }
        for g in key_markers:
            row[f"base_{g}"] = round(float(vec[g2i[g]]), 4) if g in g2i else 0.0
        meta_rows.append(row)

    # Pooled PAD and CTL for Pericyte_SMC and Endothelium
    for ctype in ["Pericyte_SMC", "Endothelium"]:
        for cond in ["PAD", "CTL"]:
            mask = ((adata.obs["cell_type"] == ctype) & (adata.obs["condition"] == cond)).values
            register(f"POOLED_{cond}_{ctype}", mask, "pooled", "ALL", cond, ctype)

    # Individual PAD biopsy libraries (6 high-depth PAD) + 2 Controls
    pad_samples = [
        "GSM7495918_PAD", "GSM7495919_PAD",
        "GSM7495923_PAD", "GSM7495924_PAD",
        "GSM7495928_PAD", "GSM7495929_PAD",
    ]
    ctl_samples = ["GSM7495917_Control", "GSM7495921_Control"]

    for s in pad_samples + ctl_samples:
        cond = "PAD" if "PAD" in s else "CTL"
        for ctype in ["Pericyte_SMC", "Endothelium"]:
            if cond == "CTL" and ctype == "Endothelium":
                continue
            mask = ((adata.obs["sample"] == s) & (adata.obs["cell_type"] == ctype)).values
            register(f"{s}__{ctype}", mask, "patient", s, cond, ctype)

    # Empirical disease signatures (PAD - CTL)
    disease_sigs: dict[str, dict[str, float]] = {}
    for ctype in ["Pericyte_SMC", "Endothelium"]:
        pad_v = profiles[f"POOLED_PAD_{ctype}"]
        ctl_v = profiles[f"POOLED_CTL_{ctype}"]
        diff = pad_v - ctl_v
        # Keep genes with non-trivial difference (|diff| >= 0.02)
        disease_sigs[f"gse235143_{ctype}_full"] = {
            tahoe_genes[i]: float(diff[i])
            for i in range(len(tahoe_genes))
            if abs(diff[i]) >= 0.02
        }

    # Published/computed REPL_DE_pseudobulk DEGs
    de_df = pd.read_csv(PAD_DE_CSV)
    for ctype in ["Pericyte_SMC", "Endothelium"]:
        sub = de_df[de_df["cell_type"] == ctype]
        disease_sigs[f"gse235143_{ctype}_degs"] = {
            str(r["gene"]).upper(): float(r["logfc"])
            for _, r in sub.iterrows()
            if str(r["gene"]).upper() in g2i
        }

    # Bulk GSE120642 Intermittent Claudicant (IC) vs Healthy Adult (HA)
    bulk = pd.read_csv(BULK_CPM, sep="\t")
    ha_cols = [c for c in bulk.columns if c.startswith("HA-")]
    ic_cols = [c for c in bulk.columns if c.startswith("IC-")]
    cli_cols = [c for c in bulk.columns if c.startswith("CLI-")]
    print(
        f"GSE120642 bulk cohorts: HA={len(ha_cols)}, IC={len(ic_cols)}, CLI={len(cli_cols)}",
        flush=True,
    )
    ha_mean = np.log2(bulk[ha_cols].mean(axis=1).values + 1.0)
    ic_mean = np.log2(bulk[ic_cols].mean(axis=1).values + 1.0)
    cli_mean = np.log2(bulk[cli_cols].mean(axis=1).values + 1.0)
    bulk_syms = bulk["Gene_symbol"].astype(str).str.upper().values
    disease_sigs["gse120642_IC_vs_HA"] = {
        bulk_syms[i]: float(ic_mean[i] - ha_mean[i])
        for i in range(len(bulk_syms))
        if bulk_syms[i] in g2i and abs(ic_mean[i] - ha_mean[i]) >= 0.25
    }
    disease_sigs["gse120642_CLI_vs_HA"] = {
        bulk_syms[i]: float(cli_mean[i] - ha_mean[i])
        for i in range(len(bulk_syms))
        if bulk_syms[i] in g2i and abs(cli_mean[i] - ha_mean[i]) >= 0.5
    }
    for k, v in disease_sigs.items():
        print(f"  Disease signature '{k}': {len(v)} genes", flush=True)

    return profiles, pd.DataFrame(meta_rows), disease_sigs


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
        torch.manual_seed(2026 + b)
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


def compute_reversal_score(
    up: list[str], down: list[str], lfc: np.ndarray, g2i: dict[str, int], disease_sig: dict[str, float]
) -> tuple[float, float, int, int]:
    """Return (stage1_reversal_rw, stage2_neg_spearman, n_reversed, n_worsened).

    Positive score = drug pushes PAD-up genes DOWN and PAD-down genes UP (reverses disease).
    """
    up_rank = {g: r for r, g in enumerate(up)}
    dn_rank = {g: r for r, g in enumerate(down)}

    # Stage 1 rank-weighted reversal score:
    # If gene is UP in PAD (dis > 0) and DOWN with drug -> +weight * |dis|
    # If gene is DOWN in PAD (dis < 0) and UP with drug -> +weight * |dis|
    rw_rev = 0.0
    n_rev, n_wors = 0, 0
    for g, dis in disease_sig.items():
        if g in up_rank:
            w = 1.0 / (1.0 + up_rank[g] / 25.0)
            if dis < 0:
                rw_rev += w * min(abs(dis), 3.0)
                n_rev += 1
            else:
                rw_rev -= w * min(abs(dis), 3.0)
                n_wors += 1
        elif g in dn_rank:
            w = 1.0 / (1.0 + dn_rank[g] / 25.0)
            if dis > 0:
                rw_rev += w * min(abs(dis), 3.0)
                n_rev += 1
            else:
                rw_rev -= w * min(abs(dis), 3.0)
                n_wors += 1

    # Stage 2 continuous LFC reversal (negative Spearman correlation across disease genes)
    common = [g for g in disease_sig if g in g2i]
    if len(common) >= 10:
        d_vec = np.array([disease_sig[g] for g in common], dtype=np.float64)
        p_vec = np.array([lfc[g2i[g]] for g in common], dtype=np.float64)
        if np.std(p_vec) > 1e-12:
            rho = -float(stats.spearmanr(d_vec, p_vec).statistic)
        else:
            rho = 0.0
    else:
        rho = 0.0
    return float(rw_rev), float(rho), n_rev, n_wors


def score_run(
    up: list[str],
    down: list[str],
    lfc: np.ndarray,
    g2i: dict[str, int],
    disease_sigs: dict[str, dict[str, float]],
    ctype: str,
) -> dict:
    up_rank = {g: r for r, g in enumerate(up)}
    dn_rank = {g: r for r, g in enumerate(down)}
    out = {"n_up": len(up), "n_down": len(down)}

    for pname, pgenes in GENE_PANELS.items():
        hits_up = [g for g in pgenes if g in up_rank]
        hits_dn = [g for g in pgenes if g in dn_rank]
        rw = sum(1.0 / (1.0 + up_rank[g] / 25.0) for g in hits_up) - sum(
            1.0 / (1.0 + dn_rank[g] / 25.0) for g in hits_dn
        )
        out[f"{pname}_rw"] = float(rw)
        out[f"{pname}_up"] = ",".join(hits_up)
        out[f"{pname}_dn"] = ",".join(hits_dn)

    # Disease reversal scores
    sig_keys = [
        f"gse235143_{ctype}_full",
        f"gse235143_{ctype}_degs",
        "gse120642_IC_vs_HA",
        "gse120642_CLI_vs_HA",
    ]
    for sk in sig_keys:
        rw_rev, rho, n_rev, n_wors = compute_reversal_score(
            up, down, lfc, g2i, disease_sigs[sk]
        )
        short_k = sk.replace(f"_{ctype}_", "_ct_")
        out[f"rev_{short_k}_rw"] = rw_rev
        out[f"rev_{short_k}_rho"] = rho
        out[f"rev_{short_k}_nrev"] = n_rev
        out[f"rev_{short_k}_nwors"] = n_wors
    return out


def inferelator_overlay(
    specific_up: set[str], specific_dn: set[str], background_genes: set[str]
) -> pd.DataFrame:
    """Test enrichment of Inferelator PAD GRN regulators in cilostazol-specific genes."""
    net_dfs = []
    if INF_BULK_NET.exists():
        nb = pd.read_csv(INF_BULK_NET, sep="\t")
        nb["source"] = "inferelator_bulk"
        net_dfs.append(nb[["regulator", "target", "combined_confidences", "model_coefficient", "source"]])
    for fp in sorted(glob.glob(str(INF_TARGETED_DIR / "TABLE18_chunk*.csv"))):
        nt = pd.read_csv(fp)
        nt["source"] = "inferelator_targeted"
        net_dfs.append(nt[["regulator", "target", "combined_confidences", "model_coefficient", "source"]])

    if not net_dfs:
        return pd.DataFrame()

    net = pd.concat(net_dfs, ignore_index=True)
    net["regulator"] = net["regulator"].astype(str).str.upper()
    net["target"] = net["target"].astype(str).str.upper()
    # Keep high-confidence edges
    net = net[net["combined_confidences"] >= 0.5].drop_duplicates(
        subset=["source", "regulator", "target"]
    )
    all_spec = specific_up | specific_dn
    bg = background_genes
    rows = []
    for (src, reg), grp in net.groupby(["source", "regulator"]):
        targs = set(grp["target"]) & bg
        if len(targs) < 5:
            continue
        ov_up = targs & specific_up
        ov_dn = targs & specific_dn
        ov_all = ov_up | ov_dn
        if len(ov_all) < 2:
            continue
        a = len(ov_all)
        b = len(targs) - a
        c = len(all_spec & bg) - a
        d = len(bg) - a - b - c
        _, pval = stats.fisher_exact([[a, b], [max(0, c), max(0, d)]], alternative="greater")
        # Check directional concordance with model_coefficient
        sub_ov = grp[grp["target"].isin(ov_all)]
        pos_in_up = int(((sub_ov["target"].isin(ov_up)) & (sub_ov["model_coefficient"] > 0)).sum())
        neg_in_dn = int(((sub_ov["target"].isin(ov_dn)) & (sub_ov["model_coefficient"] < 0)).sum())
        rows.append(
            {
                "source": src,
                "regulator": reg,
                "n_targets": len(targs),
                "n_overlap": a,
                "n_up": len(ov_up),
                "n_dn": len(ov_dn),
                "fisher_p": round(float(pval), 5),
                "reg_is_shifted": (
                    "UP" if reg in specific_up else ("DN" if reg in specific_dn else "")
                ),
                "overlap_up": ",".join(sorted(ov_up)[:10]),
                "overlap_dn": ",".join(sorted(ov_dn)[:10]),
                "concordant_pos_dir": pos_in_up + neg_in_dn,
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["fisher_p", "n_overlap"], ascending=[True, False])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading CellGemma runner and Tahoe decoder...", flush=True)
    runner = CellGemmaRunner()
    decoder, mean_deltas = runner.load_decoder("tahoe")
    tahoe_genes = [g.upper() for g in runner.controls_all["tahoe"]["genes"]]
    g2i = {g: i for i, g in enumerate(tahoe_genes)}
    mean_vec = np.array([mean_deltas[g] for g in tahoe_genes], dtype=np.float32)

    print(f"Loading PAD GSE235143 H5AD from {PAD_H5AD}...", flush=True)
    adata = ad.read_h5ad(PAD_H5AD)
    profiles, meta_df, disease_sigs = build_pad_profiles_and_disease_sigs(
        adata, tahoe_genes
    )
    meta_df.to_csv(OUT_DIR / "pad_baseline_profiles.csv", index=False)

    jobs: list[dict] = []

    def add_job(part: str, prof: str, ctype: str, drug: str, conc: str, n_reps: int):
        ctrl = profiles[prof]
        baseline = np.maximum(0.0, ctrl + mean_vec)
        pert = runner.format_drug_perturbation(drug, DRUGS[drug], conc)
        prompt = build_prompt(pert, tahoe_genes, ctrl, baseline)
        for rep in range(n_reps):
            jobs.append(
                {
                    "part": part, "profile": prof, "cell_type": ctype,
                    "drug": drug, "conc": conc, "rep": rep, "prompt": prompt,
                }
            )

    # Part A: Pooled PAD Pericyte_SMC & Endothelium x 4 drugs x 3 native doses x 5 reps = 120 runs
    for ctype in ["Pericyte_SMC", "Endothelium"]:
        prof = f"POOLED_PAD_{ctype}"
        for conc in NATIVE_DOSES:
            for drug in ["Cilostazol", "Pentoxifylline", "Aspirin", "Milrinone"]:
                add_job("partA_controls", prof, ctype, drug, conc, n_reps=5)

    # Part B: Individual PAD biopsies (6 PAD + 2 CTL for SMC; 6 PAD for EC) x 0.05 vs 5 uM x 3 reps = 84 runs
    pad_samples = [
        "GSM7495918_PAD", "GSM7495919_PAD",
        "GSM7495923_PAD", "GSM7495924_PAD",
        "GSM7495928_PAD", "GSM7495929_PAD",
    ]
    ctl_samples = ["GSM7495917_Control", "GSM7495921_Control"]
    for s in pad_samples + ctl_samples:
        for conc in ["0.05 uM", "5 uM"]:
            add_job("partB_patients", f"{s}__Pericyte_SMC", "Pericyte_SMC", "Cilostazol", conc, n_reps=3)
    for s in pad_samples:
        for conc in ["0.05 uM", "5 uM"]:
            add_job("partB_patients", f"{s}__Endothelium", "Endothelium", "Cilostazol", conc, n_reps=3)

    print(f"Running {len(jobs)} total GPU inferences...", flush=True)
    _ = runner.model
    texts = generate_batched(runner, [j["prompt"] for j in jobs])

    run_rows = []
    raw_records = []
    cond_up: dict[tuple[str, str, str], Counter] = {}
    cond_dn: dict[tuple[str, str, str], Counter] = {}
    cond_lfcs: dict[tuple[str, str, str], list[np.ndarray]] = {}

    for job, txt in zip(jobs, texts):
        ctrl = profiles[job["profile"]]
        baseline = np.maximum(0.0, ctrl + mean_vec)
        up, down, _, pred_lfc = runner.reconstruct(
            txt, tahoe_genes, ctrl, baseline, decoder
        )
        sc = score_run(up, down, pred_lfc, g2i, disease_sigs, job["cell_type"])
        key = (job["profile"], job["drug"], job["conc"])
        cond_up.setdefault(key, Counter()).update(set(up))
        cond_dn.setdefault(key, Counter()).update(set(down))
        cond_lfcs.setdefault(key, []).append(pred_lfc)

        run_rows.append(
            {
                "part": job["part"],
                "profile": job["profile"],
                "cell_type": job["cell_type"],
                "drug": job["drug"],
                "conc": job["conc"],
                "rep": job["rep"],
                **sc,
                "top10_up": " ".join(up[:10]),
                "top10_dn": " ".join(down[:10]),
            }
        )
        raw_records.append(
            {
                "part": job["part"], "profile": job["profile"], "cell_type": job["cell_type"],
                "drug": job["drug"], "conc": job["conc"], "rep": job["rep"],
                "up_genes": up, "down_genes": down,
            }
        )

    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(OUT_DIR / "all_runs.csv", index=False)
    with open(OUT_DIR / "raw_gene_lists.json", "w", encoding="utf-8") as f:
        json.dump(raw_records, f)

    # Part A statistical comparisons: Cilostazol vs Aspirin & Pentoxifylline at each dose
    stat_rows = []
    metrics = [
        "angiogenesis_paracrine_rw",
        "arteriogenesis_vasoprotection_rw",
        "camp_pka_signaling_rw",
        "vascular_inflammation_rw",
        "vsmc_contractile_rw",
        "apelin_pad_axis_rw",
        "ribosomal_translation_rw",
        "rev_gse235143_ct_full_rw",
        "rev_gse235143_ct_degs_rw",
        "rev_gse120642_IC_vs_HA_rw",
        "rev_gse120642_IC_vs_HA_rho",
    ]
    part_a = runs_df[runs_df["part"] == "partA_controls"]
    for ctype in ["Pericyte_SMC", "Endothelium"]:
        prof = f"POOLED_PAD_{ctype}"
        for conc in NATIVE_DOSES:
            cilo_sub = part_a[(part_a["profile"] == prof) & (part_a["conc"] == conc) & (part_a["drug"] == "Cilostazol")]
            for comp in ["Aspirin", "Pentoxifylline", "Milrinone"]:
                comp_sub = part_a[(part_a["profile"] == prof) & (part_a["conc"] == conc) & (part_a["drug"] == comp)]
                for m in metrics:
                    x = cilo_sub[m].values
                    y = comp_sub[m].values
                    _, p = stats.mannwhitneyu(x, y, alternative="two-sided")
                    stat_rows.append(
                        {
                            "cell_type": ctype,
                            "conc": conc,
                            "comparator": comp,
                            "metric": m,
                            "cilo_mean": round(float(np.mean(x)), 3),
                            "cilo_sd": round(float(np.std(x)), 3),
                            "comp_mean": round(float(np.mean(y)), 3),
                            "comp_sd": round(float(np.std(y)), 3),
                            "diff": round(float(np.mean(x) - np.mean(y)), 3),
                            "mwu_p": round(float(p), 4),
                        }
                    )
    pd.DataFrame(stat_rows).to_csv(OUT_DIR / "partA_stats_vs_controls.csv", index=False)

    # Strictly control-subtracted Cilostazol-specific genes (>=3/5 in Cilo, <=1/5 in Aspirin AND <=1/5 in Pentoxifylline)
    spec_rows = []
    grn_all = []
    bg_genes = set(tahoe_genes)
    for ctype in ["Pericyte_SMC", "Endothelium"]:
        prof = f"POOLED_PAD_{ctype}"
        for conc in NATIVE_DOSES:
            cu = cond_up[(prof, "Cilostazol", conc)]
            cd = cond_dn[(prof, "Cilostazol", conc)]
            au = cond_up[(prof, "Aspirin", conc)]
            adn = cond_dn[(prof, "Aspirin", conc)]
            pu = cond_up[(prof, "Pentoxifylline", conc)]
            pdn = cond_dn[(prof, "Pentoxifylline", conc)]

            spec_up = {g for g, cnt in cu.items() if cnt >= 3 and au[g] <= 1 and pu[g] <= 1}
            spec_dn = {g for g, cnt in cd.items() if cnt >= 3 and adn[g] <= 1 and pdn[g] <= 1}
            # Also track shared-with-control (generic Tahoe prior!)
            shared_up = {g for g, cnt in cu.items() if cnt >= 3 and (au[g] >= 2 or pu[g] >= 2)}
            shared_dn = {g for g, cnt in cd.items() if cnt >= 3 and (adn[g] >= 2 or pdn[g] >= 2)}

            # Check which spec genes directly reverse GSE235143 PAD DEGs or IC vs HA bulk
            ct_sig = disease_sigs[f"gse235143_{ctype}_full"]
            ic_sig = disease_sigs["gse120642_IC_vs_HA"]
            rev_ct = sorted(
                [f"+{g}" for g in spec_up if ct_sig.get(g, 0) < -0.02]
                + [f"-{g}" for g in spec_dn if ct_sig.get(g, 0) > 0.02]
            )
            rev_ic = sorted(
                [f"+{g}" for g in spec_up if ic_sig.get(g, 0) < -0.25]
                + [f"-{g}" for g in spec_dn if ic_sig.get(g, 0) > 0.25]
            )

            spec_rows.append(
                {
                    "cell_type": ctype,
                    "conc": conc,
                    "n_cilo_cons_up": sum(1 for c in cu.values() if c >= 3),
                    "n_spec_up": len(spec_up),
                    "n_shared_up": len(shared_up),
                    "n_cilo_cons_dn": sum(1 for c in cd.values() if c >= 3),
                    "n_spec_dn": len(spec_dn),
                    "n_shared_dn": len(shared_dn),
                    "spec_up_genes": ",".join(sorted(spec_up, key=lambda g: -cu[g])[:35]),
                    "spec_dn_genes": ",".join(sorted(spec_dn, key=lambda g: -cd[g])[:35]),
                    "shared_up_genes": ",".join(sorted(shared_up)[:20]),
                    "reverses_PAD_ct": ",".join(rev_ct[:25]),
                    "reverses_IC_bulk": ",".join(rev_ic[:25]),
                }
            )
            if len(spec_up) + len(spec_dn) >= 5:
                grn_df = inferelator_overlay(spec_up, spec_dn, bg_genes)
                if not grn_df.empty:
                    grn_df.insert(0, "conc", conc)
                    grn_df.insert(0, "cell_type", ctype)
                    grn_all.append(grn_df.head(15))

    pd.DataFrame(spec_rows).to_csv(OUT_DIR / "partA_cilostazol_specific_genes.csv", index=False)
    if grn_all:
        pd.concat(grn_all, ignore_index=True).to_csv(
            OUT_DIR / "partC_inferelator_grn_overlay.csv", index=False
        )

    print(f"\nKill-test complete! Saved outputs to {OUT_DIR.resolve()}", flush=True)


if __name__ == "__main__":
    main()
