# GemmaCell — In Silico CellGemma Screen of Cilostazol in Human PAD Skeletal Muscle

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24737086.svg)](https://doi.org/10.5281/zenodo.24737086)

![Cilostazol PAD Summary](figures/cilostazol_pad_summary.png)

Open-science computational study using Google DeepMind's **CellGemma** (`google/cellgemma-e4b`) locally across **24 truly independent human skeletal muscle donors** (3 cohorts, ~183k cells/nuclei) to test why cilostazol improves intermittent claudication—and whether local free-drug delivery is the limiting lever.

> **Read the full `v1.1.0` Technical Note (including statistical self-audit corrections & wet-lab protocol):** [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md)

## What's New in `v1.2.0` & `v1.1.0`
- **`v1.2.0` (Negative-Tissue, Random-Shuffle & MSigDB Hallmark Control):** Added [`negative_tissue_specificity.py`](negative_tissue_specificity.py) testing `Cilostazol 0.5 uM` vs. `Aspirin` across **all 8 cell types in `GSE235143` PAD muscle + a randomly shuffled vector**, scored with **official pre-registered MSigDB Hallmark gene sets** (no custom panels). Non-SMC controls (`T_NK`, `B_cell`, `Schwann`, `Satellite`, `Endothelium`, `RANDOM_SHUFFLE`) stayed flat (`0.00–0.33` MSigDB Angiogenesis; `3–12` consensus genes; Jaccard `0.01–0.035` vs. SMC), while **`Pericyte_SMC` (the sole `PDE3A`-high cell type, 16–70× over all 7 other cell types) selectively activated 80 consensus genes, MSigDB Angiogenesis `+1.02`, MSigDB Hypoxia `+5.41`, and `3/3` `VEGFA`**.
- **`v1.1.0` (Donor-Paired Statistical Fix):** Replaced `v1.0.0`'s seed-level `N=5` stats with a **24-donor paired Wilcoxon analysis** ([`patient_level_paired_analysis.py`](patient_level_paired_analysis.py)), merging paired technical libraries into `n=1` per person (`6` PAD + `18` non-PAD) and collapsing seeds to 1 score per donor before testing.

## TL;DR Findings (`v1.1.0` — Zero Seed Pseudoreplication)

1. **Empirical human muscle `PDE3A` target bed (3 independent cohorts, independent of AI):** `PDE3A` is **30–147× higher in VSMCs/pericytes than in capillary/arteriolar endothelium** across the Ageing Atlas (12 donors), `GSE235143` PAD (7 donors), and `GSE233882` PAD (5 donors)—and stays intact in PAD even as `VEGFA`, `ADM`, `EPAS1`, `KDR`, and `APLNR` drop.
2. **Donor-paired `Pericyte_SMC` screen at `0.5 uM` (`N=24` independent donors):** Cilostazol beat **aspirin** (`24/24` donors, $p = 1.2 \times 10^{-7}$), **milrinone** (`24/24` donors, $p = 1.2 \times 10^{-7}$), and **pentoxifylline** (`22/24` donors, $p = 1.1 \times 10^{-6}$) on paracrine angiogenesis (`VEGFA` up `21/24` vs. aspirin, $p = 4.3 \times 10^{-5}$; `ADM` up `18/24` vs. pentoxifylline, $p = 1.7 \times 10^{-4}$) and preserved VSMC contractile identity (`23/24` vs. aspirin, $p = 1.0 \times 10^{-6}$). Among the **6 independent PAD patients alone**: `6/6` vs. aspirin & milrinone ($p = 0.031$), `5/6` vs. pentoxifylline ($p = 0.063$).
3. **Biphasic delivery window (`0.5 uM` vs. `5 uM`, paired within each donor):** Raising cilostazol to `5 uM` dropped angiogenesis in **`21/24` donors** ($p = 3.0 \times 10^{-5}$) and caused **severe ribosomal/translation shutdown in `22/24` donors** (median `+1.33 → -7.84`, $p = 1.1 \times 10^{-6}$; `6/6` PAD patients, $p = 0.031$). Oral cilostazol is ~98% albumin-bound (`~0.05–0.15 uM` free systemic plasma) and limited by cardiac PDE3 toxicity—pointing toward **sustained low-µM local tissue delivery** rather than a high-dose bolus.
4. **Honest downgrades & null results:** At the donor level, the anti-inflammatory shift weakened (`p=0.20` vs. pentoxifylline), raw transcriptome-wide reversal was confounded by ribosomal suppression, and genetic `PDE3A` knockdown in CellGemma did **not** phenocopy cilostazol's `VEGFA` burst. Even donor-paired $p$-values reflect *in-silico prediction consistency across human baselines*, not clinical proof. **Looking for a vascular biology bench partner** to run the 2-week VSMC + EC co-culture assay + `PDE3A` knockdown rescue.

---

## Repository Contents

| File / Folder | Description |
| --- | --- |
| [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) | Full `v1.1.0` methods, donor-paired stats, honest caveats, and 2-week bench protocol |
| [`figures/cilostazol_pad_summary.png`](figures/cilostazol_pad_summary.png) | `v1.1.0` 3-panel donor-paired summary figure (300 DPI) |
| [`patient_level_paired_analysis.py`](patient_level_paired_analysis.py) | **`v1.1.0` primary script:** 414 GPU runs across 24 truly independent human donors |
| [`negative_tissue_specificity.py`](negative_tissue_specificity.py) | **`v1.2.0` specificity control:** all 8 PAD cell types + random shuffle + official MSigDB Hallmark sets |
| [`results/`](results/) | Compact summary CSV tables (`v1_1_*` donor-paired tables + archived `v1.0.0` screens) |
| [`cellgemma.py`](cellgemma.py) | Reusable two-stage `CellGemmaRunner` + `ExpressionDecoder` wrapper |
| [`run_example.py`](run_example.py) | CLI quickstart for drugs, CRISPR knockdowns, cytokines, and CSV export |
| [`cilostazol_vascular_study.py`](cilostazol_vascular_study.py) | Exploratory screen: Human Skeletal Muscle Ageing Atlas (171 runs) |
| [`pad_cilostazol_killtest.py`](pad_cilostazol_killtest.py) | `v1.0.0` pooled PAD screen (`GSE235143` + `GSE120642`, 204 runs) |
| [`pad_sanity_check.py`](pad_sanity_check.py) | `v1.0.0` `GSE233882` replication + `PDE3A`/`PDE3B`/`SLC29A1` genetic KD check (75 runs) |
| [`generate_figures.py`](generate_figures.py) | Reproduces `figures/cilostazol_pad_summary.png` |

---

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python run_example.py --smoke-test
```

## License
- Code: MIT License ([`LICENSE`](LICENSE))
- Technical Note & Figures: CC-BY-4.0
- CellGemma weights: Apache 2.0 (`google/cellgemma-e4b`)

*Disclaimer: Strictly computational, hypothesis-generating research. Not for clinical use.*
