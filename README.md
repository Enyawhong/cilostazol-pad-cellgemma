# GemmaCell — In Silico CellGemma Screen of Cilostazol in Human PAD Skeletal Muscle

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24737086.svg)](https://doi.org/10.5281/zenodo.24737086)

![Cilostazol PAD Summary](figures/cilostazol_pad_summary.png)

Open-science computational study using Google DeepMind's **CellGemma** (`google/cellgemma-e4b`) locally on real human peripheral artery disease (PAD) skeletal muscle single-cell atlases to test why cilostazol improves intermittent claudication—and whether local free-drug delivery is the limiting lever.

> **Read the full Technical Note & wet-lab collaboration proposal:** [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md)

## TL;DR Findings

1. **Empirical human muscle `PDE3A` target bed (3 independent human cohorts, independent of AI):** `PDE3A` is **30–147× higher in VSMCs/pericytes than in capillary/arteriolar endothelium** across the Human Skeletal Muscle Ageing Atlas (19k cells), `GSE235143` PAD (106k cells), and `GSE233882` PAD (58k nuclei)—and stays intact in PAD even as `VEGFA`, `ADM`, `EPAS1`, `KDR`, and `APLNR` decline.
2. **Control-subtracted PAD kill-test (`GSE235143`, `N=5` replicates):** At **`0.5 uM` free drug** in PAD `Pericyte_SMC`, cilostazol significantly outperformed **pentoxifylline**, **aspirin**, and **milrinone** on empirical PAD disease reversal ($p = 0.0079$ vs. aspirin & pentoxifylline; $p = 0.0119$ vs. milrinone), paracrine angiogenesis ($p = 0.045$ vs. aspirin; $p = 0.026$ vs. milrinone), and VSMC contractile preservation ($p = 0.041$ vs. aspirin).
3. **Cross-cohort replication (`GSE233882`, `N=5` replicates):** Cilostazol again significantly beat aspirin and pentoxifylline at `0.05` and `0.5 uM` in both `Pericyte_SMC` ($p = 0.0079$) and `Endothelial` cells ($p = 0.0079$).
4. **Biphasic delivery window:** The cilostazol-specific angiogenic program peaks at **`0.05–0.5 uM` free drug** and collapses into ribosomal/translation suppression at `5–50 uM`—pointing toward **sustained low-µM local tissue delivery** (overcoming 95–98% albumin binding and poor PAD inflow without cardiac PDE3 toxicity) rather than a high-dose bolus.
5. **Honest caveat & bench call:** Genetic `PDE3A` knockdown in CellGemma did **not** phenocopy cilostazol's `VEGFA` burst (likely due to zero `PDE3A` in K562 CRISPR training data and/or polypharmacology). **Looking for a vascular biology bench partner** to test the VSMC + EC co-culture dose-response (`0.02–10 uM` free cilostazol) + `PDE3A` knockdown rescue.

---

## Repository Contents

| File / Folder | Description |
| --- | --- |
| [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) | Full methods, statistical tables, honest limitations, and 2-week bench protocol |
| [`figures/cilostazol_pad_summary.png`](figures/cilostazol_pad_summary.png) | 3-panel summary figure (300 DPI) |
| [`results/`](results/) | Compact summary CSV tables from all screens (`GSE235143`, `GSE233882`, Ageing Atlas) |
| [`cellgemma.py`](cellgemma.py) | Reusable two-stage `CellGemmaRunner` + `ExpressionDecoder` wrapper |
| [`run_example.py`](run_example.py) | CLI quickstart for drugs, CRISPR knockdowns, cytokines, and CSV export |
| [`cilostazol_vascular_study.py`](cilostazol_vascular_study.py) | Screen 1: Human Skeletal Muscle Ageing Atlas (171 runs) |
| [`pad_cilostazol_killtest.py`](pad_cilostazol_killtest.py) | Screen 2: `GSE235143` PAD kill-test + `GSE120642` bulk reversal (204 runs) |
| [`pad_sanity_check.py`](pad_sanity_check.py) | Screen 3: `GSE233882` PAD replication + `PDE3A`/`PDE3B`/`SLC29A1` KD check (75 runs) |
| [`generate_figures.py`](generate_figures.py) | Reproduces `figures/cilostazol_pad_summary.png` |

---

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

# Run a quick smoke test on google/cellgemma-e4b
python run_example.py --smoke-test
```

To reproduce the PAD screens, place the public GEO/CELLxGENE datasets (`human_muscle_endo_smc.h5ad`, `gse235143_annotated.h5ad`, `gse233882_annotated.h5ad`, `GSE120642_TMM_cpm.txt.gz`) in `data/` (or set `PAD_DATA_DIR`).

## License

- Code: MIT License ([`LICENSE`](LICENSE))
- Technical Note & Figures: CC-BY-4.0 (attribution requested when building on this hypothesis)
- CellGemma model weights: Apache 2.0 (`google/cellgemma-e4b`)

*Disclaimer: Strictly computational, hypothesis-generating research. Not for clinical use.*
