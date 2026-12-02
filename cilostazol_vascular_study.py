"""CellGemma in-silico study of Cilostazol in human skeletal muscle vascular cells.

Uses real human skeletal muscle single-cell RNA-seq data (Human Skeletal Muscle
Ageing Atlas - Endothelium and SMC, 19,317 whole cells across 12 donors) to test:
  Arm 1: On-target calibration (Cilostazol vs. Milrinone, Forskolin, Aspirin)
  Arm 2: Delivery / dose-response sweep (0.1, 0.5, 2, 10, 50 uM)
  Arm 3: Patient stratification across young (15-30) vs. aged (60-75) donors
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

import anndata as ad
import numpy as np
import pandas as pd
import torch

from cellgemma import CellGemmaRunner, build_prompt, parse_genes

H5AD_PATH = Path("data/human_muscle_endo_smc.h5ad")
OUT_DIR = Path("outputs/cilostazol_vascular_study")

# Canonical SMILES (PubChem)
DRUGS = {
    "Cilostazol": "O=C1CCc2c(N1)ccc(c2)OCCCCc1nnnn1C1CCCCC1",
    "Milrinone": "Cc1[nH]c(=O)c(C#N)cc1-c1ccncc1",
    "Forskolin": "CC(=O)O[C@H]1[C@H]([C@@H]2[C@]([C@H](CCC2(C)C)O)([C@@]3([C@@]1(O[C@@](CC3=O)(C)C=C)C)O)C)O",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
}

GENE_PANELS = {
    "angiogenesis_sprouting": [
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
        "LMOD1", "MYOCD", "SMTN", "RAMP1", "DES", "PLN",
    ],
    "vsmc_prolif_synthetic": [
        "MKI67", "TOP2A", "CCND1", "CCNB1", "CDK1", "PCNA", "E2F1", "MYC",
        "SPP1", "FN1", "COL1A1", "COL3A1", "MMP2", "MMP9", "PDGFRB",
    ],
    "cell_cycle_arrest": [
        "CDKN1A", "CDKN1B", "CDKN2A", "BTG1", "BTG2", "GADD45A", "GADD45B",
        "ERRFI1", "TP53", "FOXO3",
    ],
    "er_stress_toxicity": [
        "DDIT3", "ATF4", "HSPA5", "HSP90B1", "XBP1", "TRIB3", "CHAC1",
        "GDF15", "PPP1R15A", "SQSTM1", "PDIA4", "CALR", "HERPUD1",
    ],
}

TAHOE_LIBSIZE_TARGET = 1543.0
REPLICATES = 3
MAX_NEW_TOKENS = 512
BATCH_SIZE = 16
TEMPERATURE = 0.7


def build_pseudobulk_profiles(
    adata: ad.AnnData, tahoe_genes: list[str]
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Sum raw UMI counts per vascular group, align to Tahoe genes, normalize & log1p."""
    raw = adata.raw.to_adata()
    sym_map = adata.var["SYMBOL"].astype(str).to_dict()
    raw_syms = np.array([sym_map.get(idx, idx).upper() for idx in raw.var_names])

    # Map Tahoe gene symbol -> indices in raw (handle any duplicate symbols by summing)
    sym_to_cols: dict[str, list[int]] = {}
    for col_i, s in enumerate(raw_syms):
        sym_to_cols.setdefault(s, []).append(col_i)

    matched = sum(1 for g in tahoe_genes if g in sym_to_cols)
    print(f"Matched {matched}/{len(tahoe_genes)} Tahoe protein-coding genes in H5AD.")

    def make_profile(mask: np.ndarray) -> np.ndarray:
        raw_sum = np.asarray(raw.X[mask].sum(axis=0)).ravel().astype(np.float64)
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
    key_baseline_genes = [
        "PDE3A", "PDE3B", "KDR", "VEGFA", "NOS3", "ANGPT2", "DLL4", "KLF2",
        "PFKFB3", "HIF1A", "ATF3", "CCL2", "ACTA2", "MYH11", "CDKN1A", "AKAP12",
    ]

    def register(name: str, mask: np.ndarray, group_kind: str, donor: str, age: str, celltype: str):
        n_cells = int(mask.sum())
        vec = make_profile(mask)
        profiles[name] = vec
        row = {
            "profile": name,
            "kind": group_kind,
            "donor": donor,
            "age_group": age,
            "celltype": celltype,
            "n_cells": n_cells,
        }
        for g in key_baseline_genes:
            row[f"base_{g}"] = round(float(vec[g2i[g]]), 4) if g in g2i else 0.0
        meta_rows.append(row)

    # Pooled vascular subtypes
    for st in ["Cap", "Cap-CCL2+", "Arteriole", "SMC", "SMC-CCL2+"]:
        mask = (adata.obs["annotation_level2"] == st).values
        register(st, mask, "subtype", "ALL", "ALL", st)

    # Individual human donors (Young vs. Aged) for CapEC and SMC
    donors = [
        ("470BR", "15-20"),
        ("411C", "25-30"),
        ("362C", "60-65"),
        ("367C", "70-75"),
        ("339C", "70-75"),
    ]
    for donor_id, age in donors:
        for comp in ["CapEC", "SMC"]:
            mask = (
                (adata.obs["donor_id"] == donor_id)
                & (adata.obs["annotation_level1"] == comp)
            ).values
            name = f"{donor_id}_{age}_{comp}"
            register(name, mask, "donor", donor_id, age, comp)

    return profiles, pd.DataFrame(meta_rows)


def generate_batched(
    runner: CellGemmaRunner,
    prompts: list[str],
    batch_size: int = BATCH_SIZE,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
) -> list[str]:
    """Run batched left-padded generation on GPU."""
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
        torch.manual_seed(1000 + b)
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
            f"  Batch {b+1:2d}/{n_batches} ({len(chunk):2d} runs): "
            f"{dt:.1f}s (total {elapsed:.1f}s)",
            flush=True,
        )
    return outputs_text


def score_run(
    up: list[str],
    down: list[str],
    lfc: np.ndarray,
    g2i: dict[str, int],
) -> dict:
    """Compute both Stage 1 signed hit counts/rank scores and Stage 2 mean LFC per panel."""
    up_rank = {g: r for r, g in enumerate(up)}
    down_rank = {g: r for r, g in enumerate(down)}
    scores = {"n_up": len(up), "n_down": len(down)}

    for panel_name, panel_genes in GENE_PANELS.items():
        present = [g for g in panel_genes if g in g2i]
        # Stage 2 continuous LFC mean over panel
        panel_lfcs = [float(lfc[g2i[g]]) for g in present]
        scores[f"{panel_name}_lfc"] = float(np.mean(panel_lfcs)) if panel_lfcs else 0.0
        # Stage 1 residual hits (net up - down, and rank-weighted score)
        hits_up = [g for g in present if g in up_rank]
        hits_dn = [g for g in present if g in down_rank]
        scores[f"{panel_name}_up"] = len(hits_up)
        scores[f"{panel_name}_dn"] = len(hits_dn)
        scores[f"{panel_name}_net"] = len(hits_up) - len(hits_dn)
        # Rank-weighted score: higher weight for earlier ranks
        rw = sum(1.0 / (1.0 + up_rank[g] / 25.0) for g in hits_up) - sum(
            1.0 / (1.0 + down_rank[g] / 25.0) for g in hits_dn
        )
        scores[f"{panel_name}_rw"] = float(rw)
    return scores


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading CellGemma runner and Tahoe decoder...", flush=True)
    runner = CellGemmaRunner()
    decoder, mean_deltas = runner.load_decoder("tahoe")
    tahoe_genes = [g.upper() for g in runner.controls_all["tahoe"]["genes"]]
    g2i = {g: i for i, g in enumerate(tahoe_genes)}
    mean_vec = np.array([mean_deltas[g] for g in tahoe_genes], dtype=np.float32)

    print(f"Loading human muscle vascular H5AD from {H5AD_PATH}...", flush=True)
    adata = ad.read_h5ad(H5AD_PATH)
    profiles, baseline_df = build_pseudobulk_profiles(adata, tahoe_genes)
    baseline_df.to_csv(OUT_DIR / "baseline_profiles.csv", index=False)

    # Build unique condition list across all 3 arms (deduplicating Arm1/Arm2 10 uM overlap)
    jobs: list[dict] = []
    seen_conds: set[tuple[str, str, str]] = set()

    def add_condition(arm: str, profile: str, drug: str, conc: str):
        key = (profile, drug, conc)
        if key in seen_conds:
            return
        seen_conds.add(key)
        ctrl = profiles[profile]
        baseline = np.maximum(0.0, ctrl + mean_vec)
        pert = runner.format_drug_perturbation(drug, DRUGS[drug], conc)
        prompt = build_prompt(pert, tahoe_genes, ctrl, baseline)
        for rep in range(REPLICATES):
            jobs.append(
                {
                    "arm": arm,
                    "profile": profile,
                    "drug": drug,
                    "conc": conc,
                    "rep": rep,
                    "prompt": prompt,
                }
            )

    # Arm 1: On-target controls (4 vascular subtypes x 4 drugs at 10 uM)
    for prof in ["Cap", "Cap-CCL2+", "Arteriole", "SMC"]:
        for drug in ["Cilostazol", "Milrinone", "Forskolin", "Aspirin"]:
            add_condition("arm1_controls", prof, drug, "10 uM")

    # Arm 2: Delivery concentration sweep (5 vascular subtypes x 5 doses of Cilostazol)
    for prof in ["Cap", "Cap-CCL2+", "Arteriole", "SMC", "SMC-CCL2+"]:
        for conc in ["0.1 uM", "0.5 uM", "2 uM", "10 uM", "50 uM"]:
            add_condition("arm2_dose_sweep", prof, "Cilostazol", conc)

    # Arm 3: Donor stratification (5 donors x 2 compartments x 2 doses of Cilostazol)
    for donor_id, age in [
        ("470BR", "15-20"),
        ("411C", "25-30"),
        ("362C", "60-65"),
        ("367C", "70-75"),
        ("339C", "70-75"),
    ]:
        for comp in ["CapEC", "SMC"]:
            prof = f"{donor_id}_{age}_{comp}"
            for conc in ["0.5 uM", "10 uM"]:
                add_condition("arm3_donors", prof, "Cilostazol", conc)

    print(
        f"Running {len(jobs)} total inferences ({len(seen_conds)} unique conditions x {REPLICATES} reps)...",
        flush=True,
    )
    # Force model load before timing batches
    _ = runner.model
    texts = generate_batched(runner, [j["prompt"] for j in jobs])

    # Reconstruct Stage 2 expression/LFC and score every run
    run_rows = []
    raw_records = []
    cond_gene_up: dict[tuple[str, str, str], Counter] = {}
    cond_gene_dn: dict[tuple[str, str, str], Counter] = {}
    cond_lfcs: dict[tuple[str, str, str], list[np.ndarray]] = {}

    for job, txt in zip(jobs, texts):
        ctrl = profiles[job["profile"]]
        baseline = np.maximum(0.0, ctrl + mean_vec)
        up, down, pred_expr, pred_lfc = runner.reconstruct(
            txt, tahoe_genes, ctrl, baseline, decoder
        )
        sc = score_run(up, down, pred_lfc, g2i)
        key = (job["profile"], job["drug"], job["conc"])
        cond_gene_up.setdefault(key, Counter()).update(set(up))
        cond_gene_dn.setdefault(key, Counter()).update(set(down))
        cond_lfcs.setdefault(key, []).append(pred_lfc)

        row = {
            "arm": job["arm"],
            "profile": job["profile"],
            "drug": job["drug"],
            "conc": job["conc"],
            "rep": job["rep"],
            **sc,
            "top_up_10": " ".join(up[:10]),
            "top_dn_10": " ".join(down[:10]),
        }
        run_rows.append(row)
        raw_records.append(
            {
                "arm": job["arm"],
                "profile": job["profile"],
                "drug": job["drug"],
                "conc": job["conc"],
                "rep": job["rep"],
                "up_genes": up,
                "down_genes": down,
            }
        )

    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(OUT_DIR / "all_runs.csv", index=False)

    with open(OUT_DIR / "raw_gene_lists.json", "w", encoding="utf-8") as f:
        json.dump(raw_records, f)

    # Aggregate condition summary (mean across replicates) + consensus genes (>=2/3 reps)
    num_cols = [
        c for c in runs_df.columns
        if c not in ("arm", "profile", "drug", "conc", "rep", "top_up_10", "top_dn_10")
    ]
    summary_df = (
        runs_df.groupby(["profile", "drug", "conc"], as_index=False)[num_cols].mean()
    )

    consensus_rows = []
    for key, lfc_list in cond_lfcs.items():
        prof, drug, conc = key
        mean_lfc = np.mean(lfc_list, axis=0)
        cons_up = [g for g, cnt in cond_gene_up[key].most_common() if cnt >= 2]
        cons_dn = [g for g, cnt in cond_gene_dn[key].most_common() if cnt >= 2]
        # Track consensus hits inside each biological panel
        panel_hits = {}
        for pname, pgenes in GENE_PANELS.items():
            pset = set(pgenes)
            pu = [g for g in cons_up if g in pset]
            pdn = [g for g in cons_dn if g in pset]
            panel_hits[f"{pname}_cons_up"] = ",".join(pu)
            panel_hits[f"{pname}_cons_dn"] = ",".join(pdn)
        # Top LFC genes overall
        order = np.argsort(mean_lfc)
        top_up_lfc = [f"{tahoe_genes[i]}({mean_lfc[i]:+.3f})" for i in order[-12:][::-1]]
        top_dn_lfc = [f"{tahoe_genes[i]}({mean_lfc[i]:+.3f})" for i in order[:12]]
        consensus_rows.append(
            {
                "profile": prof,
                "drug": drug,
                "conc": conc,
                "n_cons_up": len(cons_up),
                "n_cons_dn": len(cons_dn),
                "cons_up_top25": ",".join(cons_up[:25]),
                "cons_dn_top25": ",".join(cons_dn[:25]),
                "top_lfc_up": " ".join(top_up_lfc),
                "top_lfc_dn": " ".join(top_dn_lfc),
                **panel_hits,
            }
        )

    cons_df = pd.DataFrame(consensus_rows)
    full_summary = summary_df.merge(cons_df, on=["profile", "drug", "conc"])
    full_summary.to_csv(OUT_DIR / "condition_summary.csv", index=False)

    # Also compute pairwise Jaccard overlap between Cilostazol and Milrinone/Forskolin/Aspirin in Arm 1
    sim_rows = []
    for prof in ["Cap", "Cap-CCL2+", "Arteriole", "SMC"]:
        c_up = {g for g, c in cond_gene_up[(prof, "Cilostazol", "10 uM")].items() if c >= 2}
        c_dn = {g for g, c in cond_gene_dn[(prof, "Cilostazol", "10 uM")].items() if c >= 2}
        c_lfc = np.mean(cond_lfcs[(prof, "Cilostazol", "10 uM")], axis=0)
        for other in ["Milrinone", "Forskolin", "Aspirin"]:
            o_up = {g for g, c in cond_gene_up[(prof, other, "10 uM")].items() if c >= 2}
            o_dn = {g for g, c in cond_gene_dn[(prof, other, "10 uM")].items() if c >= 2}
            o_lfc = np.mean(cond_lfcs[(prof, other, "10 uM")], axis=0)
            j_up = len(c_up & o_up) / max(1, len(c_up | o_up))
            j_dn = len(c_dn & o_dn) / max(1, len(c_dn | o_dn))
            corr = float(np.corrcoef(c_lfc, o_lfc)[0, 1])
            sim_rows.append(
                {
                    "profile": prof,
                    "comparator": other,
                    "jaccard_up": round(j_up, 3),
                    "jaccard_dn": round(j_dn, 3),
                    "pearson_lfc": round(corr, 3),
                    "shared_up": ",".join(sorted(c_up & o_up)[:15]),
                    "shared_dn": ",".join(sorted(c_dn & o_dn)[:15]),
                }
            )
    pd.DataFrame(sim_rows).to_csv(OUT_DIR / "arm1_drug_similarity.csv", index=False)
    print(f"\nDone! All results saved to {OUT_DIR.resolve()}", flush=True)


if __name__ == "__main__":
    main()
