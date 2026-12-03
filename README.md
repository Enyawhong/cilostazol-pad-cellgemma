# cilostazol-pad-cellgemma

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24737086.svg)](https://doi.org/10.5281/zenodo.24737086)

Exploratory computational notebook testing cilostazol on public human peripheral artery disease (PAD) skeletal muscle single-cell datasets using Google DeepMind's `google/cellgemma-e4b`.

![Summary Figure](figures/cilostazol_pad_summary.png)

## Background

In vascular surgery clinic, cilostazol improves walking distance in some intermittent claudication patients over weeks to months, while barely helping others. Acute platelet inhibition and vasodilation do not fully explain that delayed timeline. This notebook tests a simple hypothesis: whether cilostazol induces a pro-angiogenic transcriptional response in human skeletal muscle vascular cells, and whether response depends on free local drug concentration.

All inference was run locally on an NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB VRAM, PyTorch `bfloat16`, batch size 16-24, ~20 minutes total GPU runtime across ~800 batched 512-token inferences). Everything here is an in silico hypothesis. None of it proves clinical or biological efficacy without wet-lab experiments.

## Summary of Outputs

Full tables and methods are in [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md).

1. **Human muscle `PDE3A` baseline (public GEO / CELLxGENE data, no AI model):** Across three independent human skeletal muscle datasets (Ageing Atlas, 12 donors; `GSE235143` PAD, 7 unique donors; `GSE233882` PAD, 5 unique donors), `PDE3A` expression is 30x to 147x higher in VSMCs/pericytes (`Pericyte_SMC`) than in endothelial cells, and stays intact in PAD biopsies while `VEGFA`, `ADM`, `EPAS1`, `KDR`, and `APLNR` decline.
2. **Donor-paired comparison at `0.5 uM` (`patient_level_paired_analysis.py`):** Paired technical libraries in `GSE235143` were merged so each human subject counts once (`N = 24` independent donors: 6 PAD patients, 18 non-PAD donors). Three random sampling seeds were averaged into one score per donor before paired testing. In `Pericyte_SMC`, cilostazol scored higher than aspirin in 24/24 donors (median paired delta +1.75), milrinone in 24/24 (+2.15), and pentoxifylline in 22/24 (+1.18). In the 6 PAD patients alone: 6/6 vs. aspirin and milrinone, 5/6 vs. pentoxifylline (median 2.25 vs. 0.43; `GSE235143_PAD_2` did not respond).
3. **Dose comparison (`0.5 uM` vs. `5 uM` within the same 24 donors):** Increasing cilostazol from `0.5 uM` to `5 uM` lowered the angiogenesis score in 21/24 donors (median 1.87 down to 1.14) and caused broad ribosomal/translation downregulation in 22/24 donors (median +1.33 down to -7.84; 6/6 PAD patients). Because oral cilostazol is ~95-98% bound to plasma albumin (~0.05-0.15 uM free systemic plasma, likely lower in poorly perfused ischemic muscle) and systemic dose escalation is limited by cardiac PDE3 toxicity, sustained low-micromolar local delivery may be worth testing rather than a high-dose local bolus.
4. **Negative-tissue and random-shuffle checks (`negative_tissue_specificity.py`):** Running `0.5 uM` cilostazol vs. aspirin across all 8 cell types in `GSE235143` PAD muscle plus a randomly shuffled expression vector, scored on standard MSigDB Hallmark sets (not custom lists), produced flat outputs in non-SMC cells (`T_NK`, `B_cell`, `Schwann`, `Satellite`, `Endothelium`, and `RANDOM_SHUFFLE`: 0.00-0.33 on `HALLMARK_ANGIOGENESIS`, 3-12 consensus genes, Jaccard 0.01-0.035 vs. `Pericyte_SMC`). `Pericyte_SMC` was the only cell type that responded strongly (80 consensus genes, `HALLMARK_ANGIOGENESIS` +1.02, `HALLMARK_HYPOXIA` +5.41, `VEGFA` up in 3/3 runs).
5. **External wet-lab checks, `l1000` decoder, and unbound PK / `CYP2C19` (`wetlab_l1000_geo_check.py`):**
   - **Real wet-lab LINCS L1000:** Cilostazol upregulated `ANGPT1`, `CXCL12` (SDF-1), `ACTA2`, `MYLK`, `COL6A3`, `AKAP12`, and `ANGPT2` (in primary human mesenchymal stromal cells, `ASC`), while pentoxifylline downregulated `VEGFA`, `JAG1`, and `HMOX1`. Swapping CellGemma to its `l1000` decoder replicated `Pericyte_SMC` selectivity (54 consensus genes at `0.5 uM` vs. 1 at `10 uM` and 1-2 for pentoxifylline/milrinone).
   - **Real wet-lab `GSE297400` (199 primary human fibroblast samples, `7.8-8,000 nM`):** Fibroblasts lack `PDE3A` (`0.72 CPM` vs. `158.1 CPM` in human PAD `Pericyte_SMC`), so PDE3 inhibitors were flat, whereas a matched PDE4 inhibitor (roflumilast, matching `75 CPM` PDE4A/B/D) **doubled `VEGFA` (+1.05 log2FC) and `CXCL12` (+1.09 log2FC)** across all 11 doses without ribosomal shutdown up to `8 uM`.
   - **FDA-label unbound PK & `CYP2C19`:** Oral `100 mg BID` yields only ~`0.07-0.14 uM` potency-adjusted unbound peak drug (parent `0.03-0.11 uM` plus `OPC-13015` `0.03-0.06 uM` equivalents), below cilostazol's `0.20-0.57 uM` PDE3 $IC_{50}$ in typical fasting `CYP2C19` extensive metabolizers. Local delivery targeting `0.2-0.5 uM` unbound drug (testing `5 uM` as an upper-bound check) bypasses hepatic `CYP2C19` variability, 95-98% albumin binding, and cardiac PDE3 toxicity.
6. **What did not hold up:**
   - The anti-inflammatory signal washed out across individual donors (no meaningful separation vs. pentoxifylline, and wet-lab L1000 upregulated `CXCL8`/`VCAM1`/`ATF3`).
   - Neither real wet-lab L1000 (`10 uM`) nor `GSE297400` (`8 uM`) showed ribosomal shutdown, so the `5 uM` ribosomal cliff predicted by CellGemma-Tahoe remains an open bench question.
   - Raw transcriptome-wide PAD reversal scores were confounded by ribosomal gene suppression.
   - Genetic `PDE3A` knockdown in CellGemma did not phenocopy cilostazol's `VEGFA` response (K562, the model's CRISPR training line, has near-zero `PDE3A`, and cilostazol may act through additional pathways).
   - No public GEO dataset exists for cilostazol in human VSMCs, ECs, or PAD muscle; predictions on primary human VSMCs remain unverified outside a dish.

## Files

- `cellgemma.py` - Wrapper for loading `google/cellgemma-e4b` and dataset `ExpressionDecoder`s
- `run_example.py` - CLI runner for single drug or knockdown prompts
- `patient_level_paired_analysis.py` - Primary 24-donor paired script (414 GPU runs, 3 seeds collapsed per donor)
- `negative_tissue_specificity.py` - All 8 `GSE235143` PAD cell types + random shuffle + MSigDB Hallmark check (54 GPU runs)
- `wetlab_l1000_geo_check.py` - Pure empirical `GSE297400` 11-dose primary human fibroblast RNA-seq summary (no AI)
- `cilostazol_vascular_study.py` - Initial Ageing Atlas dose/control screen (171 GPU runs)
- `pad_cilostazol_killtest.py` - Earlier pooled `GSE235143` screen (204 GPU runs; superseded by donor-paired stats)
- `pad_sanity_check.py` - `GSE233882` pooled check + `PDE3A`/`PDE3B`/`SLC29A1` genetic knockdown check (75 GPU runs)
- `generate_figures.py` - Regenerates `figures/cilostazol_pad_summary.png` from CSVs in `results/`
- `results/` - Summary CSV outputs for all runs
- `TECHNICAL_NOTE.md` - Detailed methods, tables, caveats, and a proposed VSMC + EC co-culture experiment

## Reproducing Locally

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

python run_example.py --smoke-test
```

Public datasets used: Human Skeletal Muscle Ageing Atlas (CZ CELLxGENE, Endothelium and SMC), `GSE235143`, `GSE233882`, and `GSE120642` (NCBI GEO). Point scripts to local files with `PAD_DATA_DIR` (or place them in `data/`).

## Looking for a Bench Partner

I am a vascular surgeon, not a wet-lab biologist. If you work on PAD or vascular smooth muscle / endothelial co-cultures and want to test a protein-adjusted `0.02-10 uM` free cilostazol dose curve (with `PDE3A` knockdown rescue) in primary human cells, feel free to open an issue or reach out.

## License

Code is MIT ([LICENSE](LICENSE)). Text and figures are CC-BY-4.0. CellGemma weights are Apache 2.0 (`google/cellgemma-e4b`). Research use only; not for clinical use.
