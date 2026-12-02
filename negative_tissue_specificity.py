"""v1.2.0 Negative-Tissue, Random-Shuffle & Pre-Registered MSigDB Hallmark Specificity Control.

Tests whether CellGemma's Cilostazol (0.5 uM) Pericyte_SMC signal is a genuine
cell-state-dependent vascular response or a tissue-agnostic memorized Tahoe-100M
prior. Evaluates all 8 cell types from GSE235143 PAD muscle plus a randomly
shuffled expression vector, scored with official pre-registered MSigDB Hallmark
gene sets (HALLMARK_ANGIOGENESIS and core HALLMARK_HYPOXIA).
"""

from __future__ import annotations

from collections import Counter
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from cellgemma import CellGemmaRunner, build_prompt
from pad_cilostazol_killtest import DRUGS, GENE_PANELS
from patient_level_paired_analysis import generate_batched, pseudobulk_aligned

DATA_ROOT = Path(os.environ.get("PAD_DATA_DIR", "data"))
GSE235143_H5AD = Path(
    os.environ.get("GSE235143_H5AD", DATA_ROOT / "gse235143_annotated.h5ad")
)
OUT_CSV = Path("outputs/negative_tissue_killtest.csv")

# Official pre-registered MSigDB HALLMARK_ANGIOGENESIS (36 genes)
HALLMARK_ANGIOGENESIS = [
    "APOH", "APP", "CCND2", "COL3A1", "COL5A2", "CXCL6", "FGFR1", "FSTL1",
    "ITGAV", "JAG1", "KCNJ8", "LPL", "LRPAP1", "LUM", "MSX1", "NRP1", "OLR1",
    "PDGFA", "PF4", "PGLYRP1", "POSTN", "PRG2", "PTK2", "S100A4", "SERPINA5",
    "SLCO2A1", "SPP1", "STC1", "THBD", "TIMP1", "TNC", "TNFRSF21", "VAV2",
    "VCAN", "VEGFA", "VTN",
]

# Core pre-registered MSigDB HALLMARK_HYPOXIA / glycolysis hypoxia-response genes
HALLMARK_HYPOXIA_CORE = [
    "ADM", "ALDOA", "ALDOC", "ANKZF1", "ANXA2", "BHLHE40", "BNIP3", "BNIP3L",
    "DDIT3", "DDIT4", "EGLN1", "EGLN3", "ENO1", "ENO2", "ERO1A", "GAPDH",
    "GPI", "HILPDA", "HK1", "HK2", "IGFBP3", "LDHA", "MXI1", "NDRG1", "P4HA1",
    "P4HA2", "PDK1", "PFKFB3", "PFKL", "PFKP", "PGAM1", "PGK1", "PKM", "PLOD2",
    "SLC2A1", "STC1", "TPI1", "VEGFA",
]


def rw_score(up: list[str], dn: list[str], genes: list[str]) -> float:
    ur = {g: r for r, g in enumerate(up)}
    dr = {g: r for r, g in enumerate(dn)}
    return sum(1.0 / (1.0 + ur[g] / 25.0) for g in genes if g in ur) - sum(
        1.0 / (1.0 + dr[g] / 25.0) for g in genes if g in dr
    )


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    runner = CellGemmaRunner()
    decoder, mean_deltas = runner.load_decoder("tahoe")
    tahoe_genes = [g.upper() for g in runner.controls_all["tahoe"]["genes"]]
    g2i = {g: i for i, g in enumerate(tahoe_genes)}
    mean_vec = np.array([mean_deltas[g] for g in tahoe_genes], dtype=np.float32)

    ad1 = ad.read_h5ad(GSE235143_H5AD)
    cell_types = [
        "Pericyte_SMC", "Endothelium", "FAP_Fibro", "Satellite",
        "Macrophage", "T_NK", "B_cell", "Schwann",
    ]
    profiles: dict[str, np.ndarray] = {}
    for ct in cell_types:
        mask = ((ad1.obs["cell_type"] == ct) & (ad1.obs["condition"] == "PAD")).values
        profiles[ct] = pseudobulk_aligned(ad1.layers["counts"], ad1.var_names, mask, tahoe_genes)
        print(f"  {ct:14s} (n={int(mask.sum()):5d}): base_PDE3A={profiles[ct][g2i['PDE3A']]:.4f}")

    # Synthetic negative control: randomly shuffle Pericyte_SMC expression across genes
    rng = np.random.default_rng(999)
    shuf = profiles["Pericyte_SMC"].copy()
    rng.shuffle(shuf)
    profiles["RANDOM_SHUFFLE"] = shuf

    jobs = []
    for ct in cell_types + ["RANDOM_SHUFFLE"]:
        ctrl = profiles[ct]
        baseline = np.maximum(0.0, ctrl + mean_vec)
        for drug in ["Cilostazol", "Aspirin"]:
            pert = runner.format_drug_perturbation(drug, DRUGS[drug], "0.5 uM")
            prompt = build_prompt(pert, tahoe_genes, ctrl, baseline)
            for seed in range(3):
                jobs.append({"ct": ct, "drug": drug, "seed": seed, "prompt": prompt})

    _ = runner.model
    texts = generate_batched(runner, [j["prompt"] for j in jobs], batch_size=24, max_new_tokens=512)

    rows = []
    cilo_up_sets: dict[str, Counter] = {}
    for j, txt in zip(jobs, texts):
        ctrl = profiles[j["ct"]]
        baseline = np.maximum(0.0, ctrl + mean_vec)
        up, dn, _, _ = runner.reconstruct(txt, tahoe_genes, ctrl, baseline, decoder)
        if j["drug"] == "Cilostazol":
            cilo_up_sets.setdefault(j["ct"], Counter()).update(set(up))
        rows.append(
            {
                "cell_type": j["ct"],
                "drug": j["drug"],
                "seed": j["seed"],
                "custom_angio_rw": rw_score(up, dn, GENE_PANELS["angiogenesis_paracrine"]),
                "MSigDB_ANGIO_rw": rw_score(up, dn, HALLMARK_ANGIOGENESIS),
                "MSigDB_HYPOXIA_rw": rw_score(up, dn, HALLMARK_HYPOXIA_CORE),
                "VEGFA_up": 1.0 if "VEGFA" in up else 0.0,
                "ADM_up": 1.0 if "ADM" in up else 0.0,
                "top6_up": ",".join(up[:6]),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved negative-tissue specificity table to {OUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
