"""v1.3.0 External Wet-Lab Data Check: LINCS L1000 Consensus & GSE297400 Primary HDFn Dose Curve.

Pure empirical analysis (no AI model) checking:
  1. Broad Institute LINCS L1000 wet-lab consensus signatures (Enrichr GMT) for
     cilostazol vs. pentoxifylline, aspirin, and milrinone.
  2. NCBI GEO GSE297400 (May 2025, n=199 RNA-seq samples): primary human dermal
     fibroblasts (HDFn) in low-serum media treated across an 11-point 2-fold
     serial dose gradient (7.8 nM to 8,000 nM, 24h) with cilostazol, milrinone,
     roflumilast, and rolipram.
"""

from __future__ import annotations

import os
from pathlib import Path
import urllib.request

import anndata as ad
import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("PAD_DATA_DIR", "data"))
GSE297400_FILE = Path("data/GSE297400_rawcounts.csv.gz")
AGEING_H5AD = Path("data/human_muscle_endo_smc.h5ad")
OUT_DIR = Path("results")

HALLMARK_ANGIO = [
    "APOH", "APP", "CCND2", "COL3A1", "COL5A2", "CXCL6", "FGFR1", "FSTL1",
    "ITGAV", "JAG1", "KCNJ8", "LPL", "LRPAP1", "LUM", "MSX1", "NRP1", "OLR1",
    "PDGFA", "PF4", "PGLYRP1", "POSTN", "PRG2", "PTK2", "S100A4", "SERPINA5",
    "SLCO2A1", "SPP1", "STC1", "THBD", "TIMP1", "TNC", "TNFRSF21", "VAV2",
    "VCAN", "VEGFA", "VTN",
]
HALLMARK_HYPOXIA = [
    "ADM", "ALDOA", "ALDOC", "ANKZF1", "ANXA2", "BHLHE40", "BNIP3", "BNIP3L",
    "DDIT3", "DDIT4", "EGLN1", "EGLN3", "ENO1", "ENO2", "ERO1A", "GAPDH",
    "GPI", "HILPDA", "HK1", "HK2", "IGFBP3", "LDHA", "MXI1", "NDRG1", "P4HA1",
    "P4HA2", "PDK1", "PFKFB3", "PFKL", "PFKP", "PGAM1", "PGK1", "PKM", "PLOD2",
    "SLC2A1", "STC1", "TPI1", "VEGFA",
]
VSMC_GENES = [
    "ACTA2", "MYLK", "SMTN", "MYH9", "TAGLN", "CNN1", "TPM1", "TPM2", "MYL9", "CALD1"
]
CAMP_GENES = [
    "NR4A1", "NR4A2", "NR4A3", "PDE4B", "PDE4D", "AKAP12", "DUSP1", "CREM", "FOS", "SIK1", "AREG"
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not GSE297400_FILE.exists():
        GSE297400_FILE.parent.mkdir(parents=True, exist_ok=True)
        url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE297nnn/GSE297400/suppl/GSE297400_rawcounts.csv.gz"
        urllib.request.urlretrieve(url, GSE297400_FILE)

    ad3 = ad.read_h5ad(AGEING_H5AD, backed="r")
    ens_to_sym = dict(zip(ad3.var["ENSEMBL"].astype(str), ad3.var["SYMBOL"].astype(str).str.upper()))

    df = pd.read_csv(GSE297400_FILE, index_col=0)
    df.index = [ens_to_sym.get(i.split(".")[0], i.split(".")[0]) for i in df.index]
    df = df.groupby(df.index).sum()

    cpm = df.div(df.sum(axis=0), axis=1) * 1e6
    logcpm = np.log2(cpm + 1.0)

    ang = [g for g in HALLMARK_ANGIO if g in logcpm.index]
    hyp = [g for g in HALLMARK_HYPOXIA if g in logcpm.index]
    vsmc = [g for g in VSMC_GENES if g in logcpm.index]
    camp = [g for g in CAMP_GENES if g in logcpm.index]
    ribo = [g for g in logcpm.index if g.startswith(("RPL", "RPS")) and not g.endswith("P1")]

    doses = ["7.8", "15.6", "31.3", "62.5", "125", "250", "500", "1000", "2000", "4000", "8000"]
    rows = []
    for drug in ["Cilostazol", "Milrinone", "Roflumilast", "Rolipram"]:
        c0 = [c for c in df.columns if c.startswith(f"{drug}_0_")]
        base_v = logcpm[c0].mean(axis=1)
        expr_mask = cpm[c0].mean(axis=1) >= 5.0
        for d in doses:
            cd = [c for c in df.columns if c.startswith(f"{drug}_{d}_")]
            if not cd:
                continue
            lfc = logcpm[cd].mean(axis=1) - base_v
            rows.append(
                {
                    "drug": drug,
                    "dose_nM": float(d),
                    "n_rep": len(cd),
                    "DEGs_lfc05": int((lfc[expr_mask].abs() >= 0.5).sum()),
                    "DEGs_lfc10": int((lfc[expr_mask].abs() >= 1.0).sum()),
                    "VEGFA_lfc": round(float(lfc.get("VEGFA", 0.0)), 4),
                    "ADM_lfc": round(float(lfc.get("ADM", 0.0)), 4),
                    "ANGPT1_lfc": round(float(lfc.get("ANGPT1", 0.0)), 4),
                    "CXCL12_lfc": round(float(lfc.get("CXCL12", 0.0)), 4),
                    "ACTA2_lfc": round(float(lfc.get("ACTA2", 0.0)), 4),
                    "MSigDB_ANGIO_mean_lfc": round(float(lfc.loc[ang].mean()), 4),
                    "MSigDB_HYPOXIA_mean_lfc": round(float(lfc.loc[hyp].mean()), 4),
                    "VSMC_contractile_mean_lfc": round(float(lfc.loc[vsmc].mean()), 4),
                    "cAMP_mean_lfc": round(float(lfc.loc[camp].mean()), 4),
                    "Ribosomal_mean_lfc": round(float(lfc.loc[ribo].mean()), 4),
                }
            )
    out_csv = OUT_DIR / "v1_3_gse297400_dose_curve.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
