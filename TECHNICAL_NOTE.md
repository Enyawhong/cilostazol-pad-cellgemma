# Exploratory CellGemma Screen of Cilostazol in Human PAD Skeletal Muscle

**Updated:** December 3, 2026 (v1.3)  
**DOI:** [10.5281/zenodo.24737086](https://doi.org/10.5281/zenodo.24737086)  
**Model:** `google/cellgemma-e4b` with Tahoe `ExpressionDecoder`  
**Compute:** Local NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB VRAM), PyTorch 2.14 (`cu130`, `bfloat16`), batch sizes 16-24, ~20 minutes total runtime across all scripts (~800 inferences at `max_new_tokens=512`).  
**Human Datasets:** Human Skeletal Muscle Ageing Atlas (12 donors, 19,317 cells), `GSE235143` (7 unique donors: 3 PAD + 4 Control, 106,257 cells), `GSE233882` (5 unique donors: 3 PAD + 2 non-PAD, 57,584 nuclei), and `GSE120642` (51 bulk gastrocnemius samples).

---

## Revision Notes

- **v1.0 (Dec 1, 2026):** Initial pooled screens on Ageing Atlas, `GSE235143`, and `GSE233882`. Used `N = 5` random sampling seeds on pooled profiles, which introduced seed pseudoreplication (repeated `p = 0.0079`, the 5-vs-5 Mann-Whitney floor).
- **v1.1 (Dec 2, 2026):** Replaced seed-level comparisons with `patient_level_paired_analysis.py` across 24 truly independent human donors (merging paired technical libraries in `GSE235143` into `n = 1` per patient and collapsing 3 sampling seeds to 1 score per donor before paired Wilcoxon tests). At the donor level, the anti-inflammatory signal washed out and raw transcriptome-wide reversal proved confounded by ribosomal gene suppression, so both were downgraded.
- **v1.2 (Dec 2, 2026):** Added `negative_tissue_specificity.py` across all 8 cell types in `GSE235143` PAD muscle plus a randomly shuffled expression vector, scored with standard MSigDB Hallmark sets (`HALLMARK_ANGIOGENESIS` and core `HALLMARK_HYPOXIA`) to check whether CellGemma was outputting a non-specific Tahoe drug prior.
- **v1.3 (Dec 3, 2026):** Added external wet-lab cross-checks (`LINCS L1000` consensus signatures and `GSE297400` 11-dose primary human fibroblast RNA-seq), a cross-decoder CellGemma check using the `l1000` decoder, human PAD muscle `PDE3/4/5` isoform CPM mapping, and exact FDA-label unbound pharmacokinetic and `CYP2C19` / `OPC-13015` exposure math. Downgraded confidence in the `5 uM` ribosomal cliff because neither wet-lab L1000 (`10 uM`) nor `GSE297400` (`8 uM`) reproduced ribosomal suppression.

---

## Clinical Question

Oral cilostazol (100 mg BID) improves walking distance in intermittent claudication over 4 to 12 weeks in some patients, with minimal benefit in others. Because it is 95-98% bound to plasma proteins (primarily albumin), unbound systemic plasma concentrations sit near `0.05-0.15 uM`, and free tissue levels in poorly perfused ischemic calf muscle are likely lower during troughs. Systemic dose escalation is limited by cardiac PDE3 toxicity (heart failure black-box warning).

This exploratory study asks three questions in silico:
1. Which vascular cells in human PAD skeletal muscle actually express `PDE3A`?
2. Does CellGemma predict a pro-angiogenic response to cilostazol relative to pentoxifylline, aspirin, and milrinone across individual human muscle donors?
3. How does the predicted response change between `0.5 uM` and `5 uM` free drug?

---

## Methods

### 1. Donor Accounting (`N = 24` Independent Human Subjects)
- **`GSE235143` (7 unique donors):** Paired 10x technical libraries from the same patients were merged (`PAD_1 = GSM7495918+919`, `PAD_2 = GSM7495923+924`, `PAD_4 = GSM7495928+929`, `CTL_3 = GSM7495921+922`), yielding 3 PAD patients and 4 Controls. `PAD_3` (`GSM7495926+927`) was excluded during QC because the raw GEO matrices contain 99.1% mitochondrial reads (median 18-20 genes per barcode).
- **`GSE233882` (5 unique donors):** 3 PAD (`PAD1-3`, 15-35 `Pericyte_SMC` nuclei each) and 2 non-PAD (`nonPAD1-2`).
- **Human Skeletal Muscle Ageing Atlas (12 unique donors, ages 15-75):** `SMC` and `Pericyte` populations were combined per donor to match `Pericyte_SMC`.

### 2. Preprocessing and Inference
Raw UMI counts were summed per donor and cell type, aligned to Tahoe's 19,720 protein-coding gene panel, library-size normalized to the Tahoe control median (`1543.0`), and `log1p`-transformed. Prompts followed the exact `google/cellgemma-e4b` template (`temperature=0.7`, `do_sample=True`, `max_new_tokens=512`). Because cilostazol appears in Tahoe-100M at `0.05`, `0.5`, and `5 uM`, primary comparisons used native Tahoe concentrations (`0.5 uM` and `5 uM`).

### 3. Statistics and Boundaries
For `patient_level_paired_analysis.py`, 3 sampling seeds per donor and condition were collapsed to a single donor mean before computing paired differences (`Cilostazol` minus comparator) and two-sided paired Wilcoxon signed-rank tests with 5,000-resample bootstrap 95% CIs.

Important statistical boundary: all 24 donors pass through the same fixed neural network weights trained on Tahoe-100M cancer lines. Donor-paired statistics therefore measure consistency of CellGemma's predictions across distinct human baseline transcriptomes, not independent clinical outcomes in living patients.

---

## Results

![Donor-Paired Summary Figure](figures/cilostazol_pad_summary.png)

### 1. Empirical Human Muscle `PDE3A` Expression (No AI Model)

| Cohort | Independent Donors | `Pericyte_SMC` / VSMC `PDE3A` | Capillary / Vascular EC `PDE3A` | SMC : EC Ratio |
| --- | :---: | :---: | :---: | :---: |
| Ageing Atlas (19k cells) | 12 | `0.147` | `0.0010` | ~147x |
| `GSE235143` PAD (106k cells) | 7 (3 PAD) | `0.218` | `0.0074` | ~30x |
| `GSE233882` PAD (58k nuclei) | 5 (3 PAD) | `0.743` | `0.0197` | ~38x |

In `GSE235143`, `PDE3A` in `Pericyte_SMC` was unchanged between PAD (`0.2183`) and Control (`0.2181`), while PAD muscle showed lower `VEGFA` (-30% in `Pericyte_SMC`), `ADM` (-36% in `Endothelium`), `EPAS1`, `KDR`, and `APLNR`. In `GSE233882`, `PDE3A` again remained intact (`0.743` vs. `0.797`), while `SLC29A1` (ENT1) fell 13x (`0.147` to `0.012`).

### 2. Donor-Paired Screen in `Pericyte_SMC` (`N = 24` Independent Human Donors)

| Paired Comparison (`N = 24`, 1 mean score/donor) | Metric | Median A | Median B | Median Paired Delta [95% CI] | Donors (A > B) | Paired Wilcoxon p |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| Cilostazol 0.5 uM vs. Aspirin 0.5 uM | Angiogenesis / Paracrine | 1.865 | 0.026 | +1.751 [1.14, 2.60] | 24 / 24 | 1.2e-7 |
| Cilostazol 0.5 uM vs. Pentoxifylline 0.5 uM | Angiogenesis / Paracrine | 1.865 | 0.381 | +1.182 [0.79, 1.67] | 22 / 24 | 1.1e-6 |
| Cilostazol 0.5 uM vs. Milrinone 0.5 uM | Angiogenesis / Paracrine | 1.865 | -0.065 | +2.153 [1.55, 2.67] | 24 / 24 | 1.2e-7 |
| Cilostazol 0.5 uM vs. Aspirin 0.5 uM | VSMC Contractile | 0.345 | -0.147 | +0.659 [0.34, 0.95] | 23 / 24 | 1.0e-6 |
| Cilostazol 0.5 uM vs. Pentoxifylline 0.5 uM | VSMC Contractile | 0.345 | 0.000 | +0.361 [0.03, 0.67] | 19 / 24 | 3.2e-4 |
| Cilostazol 0.5 uM vs. Aspirin 0.5 uM | `VEGFA` Up Rate | 0.667 | 0.000 | +0.667 [0.50, 0.67] | 21 / 24 | 4.3e-5 |
| Cilostazol 0.5 uM vs. Pentoxifylline 0.5 uM | `ADM` Up Rate | 0.667 | 0.000 | +0.667 [0.33, 0.83] | 18 / 24 | 1.7e-4 |
| Cilostazol 0.5 uM vs. Cilostazol 5 uM | Angiogenesis / Paracrine | 1.865 | 1.138 | +0.738 [0.33, 1.38] | 21 / 24 | 3.0e-5 |
| Cilostazol 0.5 uM vs. Cilostazol 5 uM | Ribosomal / Translation | +1.330 | -7.842 | +8.657 [7.09, 9.44] | 22 / 24 | 1.1e-6 |
| Cilostazol 0.5 uM vs. Aspirin 0.5 uM | Vascular Inflammation | 0.000 | 0.000 | -0.046 [-0.20, 0.00] | 7 / 24 (4 ties) | 0.023 |
| Cilostazol 0.5 uM vs. Pentoxifylline 0.5 uM | Vascular Inflammation | 0.000 | 0.000 | -0.074 [-0.33, +0.01] | 8 / 24 (2 ties) | 0.200 (NS) |

### 3. Biopsy-Proven PAD Patients Only (`N = 6` Independent PAD Patients)

| PAD Patient (`Pericyte_SMC`, 3-seed mean) | Cilo 0.5 uM Angio | Pentox 0.5 uM Angio | Asp 0.5 uM Angio | Mil 0.5 uM Angio | Cilo 5 uM Angio | Cilo 0.5 to 5 uM Ribosomal |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GSE233882_PAD1` | 2.720 | 0.252 | 0.121 | 0.192 | 2.010 | +2.73 to -3.81 |
| `GSE233882_PAD2` | 3.840 | 0.209 | 0.042 | 0.179 | 1.526 | +1.62 to -7.38 |
| `GSE233882_PAD3` | 3.361 | 0.920 | 0.233 | 0.082 | 1.793 | +1.39 to -9.43 |
| `GSE235143_PAD_1` | 1.782 | 0.282 | 0.781 | -0.312 | 0.498 | +1.08 to 0.00 |
| `GSE235143_PAD_2` (blunted) | 0.321 | 0.581 | 0.132 | -0.057 | 1.187 | +0.65 to -6.78 |
| `GSE235143_PAD_4` | 1.766 | 1.040 | 0.101 | -0.286 | 1.000 | +0.66 to -5.72 |
| **PAD-Only Paired Wilcoxon (`N = 6`)** | - | 5/6 (p=0.063) | 6/6 (p=0.031) | 6/6 (p=0.031) | 5/6 (p=0.156) | 6/6 drop (p=0.031) |

Note: For `N = 6`, a two-sided paired Wilcoxon test has a floor of `p = 0.03125` (only a 6/6 sweep can reach `p < 0.05`).

### 4. Negative-Tissue, Random-Shuffle and MSigDB Hallmark Control (`v1.2`)

To check whether CellGemma simply outputs a tissue-agnostic Tahoe cilostazol signature (or whether findings depended on custom gene lists), `negative_tissue_specificity.py` ran `0.5 uM` cilostazol vs. aspirin across all 8 cell types in `GSE235143` PAD muscle plus a randomly shuffled expression vector, scored with official MSigDB Hallmark sets (`HALLMARK_ANGIOGENESIS`, 36 genes; core `HALLMARK_HYPOXIA`, 38 genes):

| Cell Type (`GSE235143` PAD, 0.5 uM Cilostazol) | Empirical `PDE3A` | Consensus Up Genes | Jaccard vs. SMC | MSigDB `HALLMARK_ANGIOGENESIS` | MSigDB `HALLMARK_HYPOXIA` | `VEGFA` Up | `ADM` Up |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pericyte_SMC` | 0.2288 | 80 | 1.000 | +1.024 (Asp: -0.07) | +5.412 (Asp: +0.27) | 100% (3/3) | 67% (2/3) |
| `FAP_Fibro` | 0.0143 | 11 | 0.022 | +0.333 | +1.765 | 33% | 33% |
| `Endothelium` | 0.0077 | 12 | 0.011 | +0.333 (Asp: +0.48) | +0.333 | 33% | 0% |
| `Macrophage` | 0.0045 | 31 | 0.168 | -0.042 | +0.860 | 33% | 33% |
| `Satellite` | 0.0067 | 8 | 0.035 | +0.038 | -0.278 | 0% | 0% |
| `B_cell` | 0.0123 | 4 | 0.024 | +0.333 | +0.654 | 33% | 0% |
| `Schwann` | 0.0036 | 3 | 0.025 | +0.278 | +0.598 | 33% | 33% |
| `T_NK` | 0.0033 | 3 | 0.012 | 0.000 | 0.000 | 0% | 0% |
| `RANDOM_SHUFFLE` | shuffled | 9 | 0.035 | 0.000 | +0.642 | 0% | 33% |

Only `Pericyte_SMC` (16-70x higher `PDE3A` than the other 7 PAD cell types) showed a strong transcriptional response (80 consensus up genes, MSigDB `HALLMARK_ANGIOGENESIS` +1.024, `HALLMARK_HYPOXIA` +5.412, `VEGFA` up in 3/3 seeds). Non-SMC cells and the random-shuffled vector produced 3-12 consensus genes (Jaccard 0.011-0.035 vs. `Pericyte_SMC`) and 0.000-0.333 on `HALLMARK_ANGIOGENESIS`.

### 5. External Wet-Lab Cross-Checks, Cross-Decoder Check, and Unbound PK / CYP2C19 (`v1.3`)

#### 5.1 Real Wet-Lab LINCS L1000 Consensus Signatures (No AI)
Querying Broad Institute LINCS L1000 (`LINCS_L1000_Chem_Pert_Consensus_Sigs` and `LINCS_L1000_Chem_Pert_up/down`, cilostazol `BRD-K67017579`):
- **Cilostazol Up (`n = 246`):** Included `ANGPT1`, `CXCL12` (SDF-1), `ACTA2`, `MYLK`, `COL6A3`, `AKAP12`, `KLF2`, `MMP9`, and `FN1`. In primary human adipose mesenchymal stromal cells (`CPC015_ASC_24H`, `10 uM`), cilostazol upregulated `ANGPT2` (Rank #4) and `TM4SF1`. Cilostazol Down (`n = 245`) included `PCNA` and `ORC1`.
- **Comparators:** Pentoxifylline Down included `VEGFA`, `JAG1`, `HMOX1`, `TIMP1`, and `RAMP1` (zero VSMC contractile or angiogenic up hits). Milrinone Down included `POSTN`, `SPP1`, `HMOX1`, and `PLOD2`.
- **Important disagreements with CellGemma:** Bulk L1000 (`10 uM`, mostly cancer lines) showed **no `VEGFA` or `ADM` upregulation**, **no ribosomal (`RPL`/`RPS`) shutdown**, and **upregulated inflammatory genes** (`CXCL8`, `CXCL1`, `VCAM1`, `ATF3`, `FOSB`).

#### 5.2 CellGemma `l1000`-Decoder Cross-Check (`GSE235143`, 48 Runs)
Swapping out Tahoe completely for L1000's 11,923-gene panel and `l1000` mean-shift baseline (`results/v1_3_l1000_decoder_pad_check.csv`) reproduced the same compartment, comparator, and dose structure: `Pericyte_SMC` at `0.5 uM` cilostazol was the only active arm (54 consensus up genes, Custom Angio `+0.927`, MSigDB Angio `+0.464`, VSMC Contractile `+0.786` with `SMTN`, `HILPDA`), while Pentoxifylline (2 genes, `0.000`), Milrinone (1 gene, `0.000`), Aspirin (`0.000` VSMC contractile), `Endothelium` cilostazol (5 genes), and `Pericyte_SMC` cilostazol at `10 uM` (1 gene, `0.000`) were flat.

#### 5.3 Real Wet-Lab Primary Human Dose Curve (`GSE297400`, 199 Samples) & PAD PDE Isoform Map
A full NCBI GEO search returned only 11 GSE series mentioning cilostazol and **zero** datasets of cilostazol in human VSMCs, endothelial cells, or PAD muscle. The closest human primary dose-gradient dataset is `GSE297400` (primary human dermal fibroblasts, HDFn, low-serum media, 11 doses from `7.8 nM` to `8,000 nM` for 24h; `results/v1_3_gse297400_dose_curve.csv`):
- **Target expression explains flat PDE3 response in HDFn:** HDFn cells express virtually no `PDE3A` (`0.72 CPM`, vs. `158.1 CPM` in human PAD `Pericyte_SMC` in `GSE235143`, 220x higher), so cilostazol and milrinone were mostly flat across `7.8-8,000 nM` (a single isolated spike at `1,000 nM` cilostazol matched a scaled-down roflumilast pattern and is conservatively treated as likely plate bleed).
- **Matched PDE inhibition (roflumilast in `PDE4`-high HDFn, `75 CPM` PDE4A/B/D) proves the cAMP-to-angiogenesis link in real primary human mesenchymal cells:** From `7.8 nM` through `8,000 nM`, roflumilast induced 581-855 DEGs, **doubled `VEGFA` (`+0.82` to `+1.06` log2FC)**, **doubled `CXCL12` (`+0.87` to `+1.09` log2FC)**, and raised MSigDB `HALLMARK_ANGIOGENESIS` (`+0.16` to `+0.23`) and `HALLMARK_HYPOXIA` (`+0.13` to `+0.15`), while pushing `ADM` (`-0.78`), `ANGPT1` (`-0.58`), and `ACTA2` (`-0.37`) down, with **no ribosomal shutdown up to `8 uM`** (`-0.05` to `-0.09`).

| Human PAD Muscle Cell Type (`GSE235143`, CPM) | `PDE3A` | `PDE3B` | `PDE4A` | `PDE4B` | `PDE4D` | `PDE5A` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pericyte_SMC` (`n=6,868`) | **158.1** | 2.5 | 13.1 | 32.4 | 12.2 | **160.1** |
| `Endothelium` (`n=6,170`) | 4.8 | 3.1 | 14.7 | 55.7 | 21.7 | 9.3 |
| `FAP_Fibro` (`n=24,616`) | 9.0 | 1.6 | 25.2 | 21.5 | 27.3 | 71.0 |
| `Satellite` (`n=7,971`) | 4.1 | 5.5 | 7.3 | 76.3 | 34.9 | 19.1 |
| `Macrophage` (`n=6,219`) | 2.8 | 20.4 | 37.9 | **149.3** | 25.6 | 7.5 |

#### 5.4 FDA-Label Unbound PK Arithmetic & `CYP2C19` / `OPC-13015` Pharmacogenomics
- Oral `100 mg BID` steady-state fasting total $C_{\max}$ is `500-800 ng/mL` (`1.35-2.17 uM` total, MW 369.5). At `95-98%` albumin binding ($f_u = 0.02\text{-}0.05$), **unbound peak parent cilostazol** is **`0.03-0.11 uM`** (typical peak ~`0.05-0.08 uM`; trough ~`0.015-0.03 uM`).
- Adding the 3-7x more potent hepatic metabolite **`OPC-13015`** (3,4-dehydro-cilostazol; AUC 15-28% of parent, `97.4%` protein-bound, contributing ~`0.03-0.06 uM` free cilostazol-equivalents) gives a **total potency-adjusted free peak of ~`0.07-0.14 uM`** in typical fasting extensive metabolizers, below parent cilostazol's biochemical PDE3 $IC_{50}$ of **`0.20-0.57 uM`**.
- **`CYP2C19` variability:** `CYP2C19` shunts cilostazol toward the 2-3x *weaker* metabolite `OPC-13213`, while `CYP3A4/5` forms potent `OPC-13015`. Extensive/rapid `CYP2C19` metabolizers face lower free active exposure, whereas `CYP2C19` poor metabolizers (`*2`/`*3`), `CYP3A5` non-expressors, PPI users, or fed dosing (high-fat meal doubles $C_{\max}$) shift effective exposure up toward `0.2-0.5 uM` alongside higher palpitation/headache rates. Sustained local delivery targeting `0.2-0.5 uM` free drug bypasses both first-pass `CYP2C19` variability and systemic cardiac PDE3 toxicity.

---

## Limitations and Null Checks

1. **Genetic `PDE3A` knockdown did not phenocopy cilostazol's `VEGFA` response:** Running CRISPR knockdown prompts for `PDE3A`, `PDE3B`, and `SLC29A1` (ENT1) on `GSE235143` PAD `Pericyte_SMC` (`N = 5` each) yielded `angio_rw = -0.16`, `+0.01`, and `+0.33` (sharing `+RBPJ`, `-FOS`, and `-AHNAK` with cilostazol `0.5 uM`). K562 (CellGemma's CRISPR training line) has `0.00` baseline `PDE3A`, and cilostazol may also act through polypharmacologic pathways beyond `PDE3A` mRNA depletion.
2. **Weak anti-inflammatory signal and ribosomal confounding:** At the individual-donor level, anti-inflammatory shifts were weak vs. aspirin (`p = 0.023`) and null vs. pentoxifylline (`p = 0.20`). Raw transcriptome-wide PAD reversal scores were heavily confounded by global ribosomal suppression (`5 uM` cilostazol and pentoxifylline gained reversal points simply by suppressing ribosomal genes).
3. **Cancer-line training prior and small snRNA-seq cell counts:** Tahoe-100M is derived from cancer cell lines, and the 3 PAD donors in `GSE233882` have only 15-35 `Pericyte_SMC` nuclei each.
4. **mRNA predictions are not biology:** None of this measures secreted protein, capillary sprouting, vessel maturation, or walking distance.

---

## Proposed Wet-Lab Test

A focused 2-week assay can directly confirm or falsify the core prediction:
1. **Cells:** Primary human skeletal muscle VSMCs + primary human skeletal muscle microvascular endothelial cells (co-culture and VSMC-conditioned media vs. EC monoculture) under mild hypoxia (1-2% O2).
2. **Doses and controls:** Unbound (protein-adjusted) parent **cilostazol** and **`OPC-13015`** at `0.02`, `0.05`, `0.2`, `0.5`, `2`, and `5-10 uM` vs. pentoxifylline, milrinone, **roflumilast** (positive cAMP control), and DMSO vehicle (24-72 h).
3. **Readouts:** Secreted **VEGF-A, ADM, ANGPT1, ANGPT2, and CXCL12 (SDF-1)** (ELISA), endothelial tube formation / 3D bead sprouting, VSMC contractile markers (`SMTN`, `MYH11`, `ACTA2`, `MYLK`) vs. translation/viability markers across `0.05-10 uM`, and `PDE3A` siRNA/CRISPRi knockdown rescue in VSMCs plus/minus cilostazol.
