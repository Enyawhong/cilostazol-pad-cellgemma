# In Silico Perturbation Modeling with CellGemma Identifies a PDE3A+ VSMC/Pericyte Paracrine Angiogenesis Axis and Low-Micromolar Delivery Window for Cilostazol in Peripheral Artery Disease

**Version:** `v1.2.0` (December 2, 2026) — *Donor-Paired Stats + Negative-Tissue / Random-Shuffle / MSigDB Hallmark Specificity Control*  
**DOI (Concept):** [10.5281/zenodo.24737086](https://doi.org/10.5281/zenodo.24737086)  
**Status:** Open Hypothesis & Computational Technical Note (Wet-Lab Validation Sought)  
**Model:** Google DeepMind `google/cellgemma-e4b` (Gemma 4 E4B biological foundation model + Tahoe `ExpressionDecoder`)  
**Human Datasets:** 24 truly independent human skeletal muscle donors across 3 atlases — Human Skeletal Muscle Ageing Atlas (12 donors, 19,317 cells), `GSE235143` (7 unique donors: 3 PAD + 4 Control, 106,257 cells), `GSE233882` (5 unique donors: 3 PAD + 2 non-PAD, 57,584 nuclei), plus `GSE120642` (51 bulk human gastrocnemius samples).

---

## v1.1.0 Statistical Correction & Peer-Review Changelog

Following a statistical self-audit of `v1.0.0`, we corrected **seed-level pseudoreplication**:
- **What was flawed in `v1.0.0`:** The initial Part A Mann–Whitney $p = 0.0079$ compared `N=5` stochastic sampling seeds (`temperature=0.7`) on the *same* pooled pseudobulk profile. That measured CellGemma's sampling consistency—not variance across independent human donors—and repeatedly hit the 5-vs-5 Mann–Whitney floor (`0.0079`).
- **What changed in `v1.1.0`:** In [`patient_level_paired_analysis.py`](patient_level_paired_analysis.py) (414 GPU runs), we merged paired technical libraries in `GSE235143` into unique biological subjects (`n=1` per person), assembled all **24 truly independent human skeletal muscle donors** (`6` biopsy-proven PAD patients + `18` non-PAD donors), **collapsed 3 sampling seeds to a single mean score per donor before any hypothesis test**, and ran **two-sided paired Wilcoxon signed-rank tests paired within each donor**.
- **What got stronger vs. what was downgraded:**
  - **Stronger:** Paracrine angiogenesis (`VEGFA`/`ADM`), VSMC contractile preservation, and the biphasic `0.5 uM` vs. `5 uM` ribosomal-shutdown cliff all survived donor-paired testing across all 24 independent donors ($p = 1.2 \times 10^{-7}$ to $3.0 \times 10^{-5}$) and in the 6 independent PAD patients alone (`6/6` vs. aspirin & milrinone, $p = 0.031$; `5/6` vs. pentoxifylline, $p = 0.063$; `6/6` ribosomal shutdown at `5 uM`, $p = 0.031$).
  - **Honestly downgraded:** (1) The **anti-inflammatory score** was much weaker at the donor level (modest vs. aspirin $p = 0.023$, median $\Delta = -0.046$; null vs. pentoxifylline $p = 0.20$ and null in PAD-only `N=6`). (2) Raw transcriptome-wide PAD reversal (`rev_pad_sc_rw`) is **confounded by ribosomal gene suppression** (drugs that crash ribosomal expression—such as `5 uM` cilostazol or pentoxifylline—artificially inflate raw reversal because ribosomal genes are mildly elevated in PAD `Pericyte_SMC`).
- **Interpretation boundary:** Even donor-paired $p$-values reflect **in-silico prediction consistency across distinct human baseline transcriptomes**, *not* observed clinical efficacy in living people. Wet-lab validation remains mandatory.

---

## Abstract

Cilostazol improves walking distance in intermittent claudication (peripheral artery disease, PAD) over weeks to months—a delayed trajectory poorly explained by acute platelet inhibition or vasodilation alone. We tested whether Google DeepMind's open-weights perturbation model **CellGemma** (`google/cellgemma-e4b`), applied to real human skeletal muscle single-cell atlases, supports a **paracrine angiogenesis + local free-drug delivery** hypothesis.

1. **Empirical human target asymmetry (independent of AI):** Across 3 independent human skeletal muscle atlases (24 donors, ~183k cells/nuclei), **`PDE3A` is 30–147× more highly expressed in vascular smooth muscle cells (VSMCs) and pericytes than in capillary or arteriolar endothelial cells**, and remains preserved in PAD biopsies even as `VEGFA`, `ADM`, `EPAS1` (HIF-2α), `KDR`, and `APLNR` decline.
2. **Donor-paired `Pericyte_SMC` screen (`0.5 uM`, zero seed pseudoreplication):** Collapsing 3 seeds to 1 score per independent human donor, cilostazol outperformed **aspirin** (`24/24` donors, median paired $\Delta = +1.75$, paired Wilcoxon $p = 1.2 \times 10^{-7}$), **milrinone** (`24/24` donors, $\Delta = +2.15$, $p = 1.2 \times 10^{-7}$), and **pentoxifylline** (`22/24` donors, $\Delta = +1.18$, $p = 1.1 \times 10^{-6}$) on paracrine angiogenesis (`VEGFA` up in `21/24` vs. aspirin, $p = 4.3 \times 10^{-5}$; `ADM` up in `18/24` vs. pentoxifylline, $p = 1.7 \times 10^{-4}$), and preserved VSMC contractile identity (`23/24` vs. aspirin, $p = 1.0 \times 10^{-6}$; `19/24` vs. pentoxifylline, $p = 3.2 \times 10^{-4}$). Restricted strictly to the **6 independent biopsy-proven PAD patients**, cilostazol beat aspirin (`6/6`, $p = 0.031$) and milrinone (`6/6`, $p = 0.031$) and beat pentoxifylline in `5/6` patients ($p = 0.063$; sole non-responder `GSE235143_PAD_2`).
3. **Biphasic free-drug delivery window (`0.5 uM` vs. `5 uM`, paired within donor):** Increasing free cilostazol from `0.5 uM` to `5 uM` **reduced** angiogenesis in `21/24` donors ($p = 3.0 \times 10^{-5}$; `ADM` collapsed in `18/24`, $p = 1.3 \times 10^{-4}$) and triggered **severe ribosomal/translational suppression in `22/24` donors** (median `+1.33 → -7.84`, $p = 1.1 \times 10^{-6}$; `6/6` PAD patients, $p = 0.031$). Because oral cilostazol is 95–98% albumin-bound (`~0.05–0.15 uM` free systemic plasma, lower in ischemic muscle) and systemic escalation is blocked by cardiac PDE3 toxicity, **sustained low-µM local tissue delivery (`~0.2–0.5 uM` free drug)—not a high-dose bolus—is the predicted therapeutic sweet spot.**

---

## 1. Methods

### 1.1 Independent Human Donor Roster (`N = 24`)
- **`GSE235143` (7 unique biological donors, 106,257 whole cells):** Paired GSM technical libraries (`PAD_1 = 918+919`, `PAD_2 = 923+924`, `PAD_4 = 928+929`, `CTL_3 = 921+922`) were summed into single biological subjects (`3` PAD + `4` CTL; `PAD_3` had 0 vascular cells and was excluded).
- **`GSE233882` (5 unique biological donors, 57,584 nuclei):** `3` PAD (`PAD1–3`) + `2` non-PAD (`nonPAD1–2`).
- **Human Skeletal Muscle Ageing Atlas (12 unique donors, 19,317 whole cells, ages 15–75):** `SMC` + `Pericyte` combined per donor to match `Pericyte_SMC`.

### 1.2 Preprocessing, Inference & Statistical Design
- Raw UMI counts were summed per donor × cell type, aligned to Tahoe's 19,720 protein-coding genes, library-size normalized to the Tahoe control median (`1,543.0`), and `log1p`-transformed.
- `google/cellgemma-e4b` (`bfloat16`, `temperature=0.7`, `do_sample=True`, `max_new_tokens=512`) was run across 3 sampling seeds per `(donor, drug, concentration)` on Tahoe-native tiers (`0.5 uM` and `5 uM`) with clinical comparators: **Cilostazol**, **Pentoxifylline**, **Aspirin**, and **Milrinone**.
- **Zero seed pseudoreplication:** The 3 seeds per donor × condition were averaged into **one single donor-level observation** before running **two-sided paired Wilcoxon signed-rank tests** across independent donors (`N = 24` all donors; `N = 6` PAD patients alone) with 5,000-resample bootstrap 95% CIs on median paired deltas.

---

## 2. Results

![v1.1.0 Donor-Paired Summary Figure](figures/cilostazol_pad_summary.png)

### 2.1 Empirical Human Muscle `PDE3A` Asymmetry (3 Independent Cohorts)

| Cohort | Donors | `Pericyte_SMC` / VSMC `PDE3A` | Capillary / Vascular EC `PDE3A` | Ratio (SMC : EC) |
| --- | :---: | :---: | :---: | :---: |
| Human Muscle Ageing Atlas (19k cells) | 12 | `0.147` | `0.0010` | **~147×** |
| `GSE235143` PAD (106k cells) | 7 (3 PAD) | `0.218` | `0.0074` | **~30×** |
| `GSE233882` PAD (58k nuclei) | 5 (3 PAD) | `0.743` | `0.0197` | **~38×** |

### 2.2 Primary Donor-Paired Results — All 24 Independent Human Donors (`Pericyte_SMC`)

| Comparison (Paired Within Each Donor, `N = 24`) | Metric | Median A | Median B | Median Paired $\Delta$ [95% CI] | Donors Winning | Paired Wilcoxon $p$ |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Cilostazol 0.5 uM vs. Aspirin 0.5 uM** | Angiogenesis / Paracrine | **1.865** | 0.026 | **+1.751** `[1.14, 2.60]` | **24 / 24** | **$1.2 \times 10^{-7}$** |
| **Cilostazol 0.5 uM vs. Pentoxifylline 0.5 uM** | Angiogenesis / Paracrine | **1.865** | 0.381 | **+1.182** `[0.79, 1.67]` | **22 / 24** | **$1.1 \times 10^{-6}$** |
| **Cilostazol 0.5 uM vs. Milrinone 0.5 uM** | Angiogenesis / Paracrine | **1.865** | -0.065 | **+2.153** `[1.55, 2.67]` | **24 / 24** | **$1.2 \times 10^{-7}$** |
| **Cilostazol 0.5 uM vs. Aspirin 0.5 uM** | VSMC Contractile | **0.345** | -0.147 | **+0.659** `[0.34, 0.95]` | **23 / 24** | **$1.0 \times 10^{-6}$** |
| **Cilostazol 0.5 uM vs. Pentoxifylline 0.5 uM** | VSMC Contractile | **0.345** | 0.000 | **+0.361** `[0.03, 0.67]` | **19 / 24** | **$3.2 \times 10^{-4}$** |
| **Cilostazol 0.5 uM vs. Aspirin 0.5 uM** | `VEGFA` Up Rate | **0.667** | 0.000 | **+0.667** `[0.50, 0.67]` | **21 / 24** | **$4.3 \times 10^{-5}$** |
| **Cilostazol 0.5 uM vs. Pentoxifylline 0.5 uM** | `ADM` Up Rate | **0.667** | 0.000 | **+0.667** `[0.33, 0.83]` | **18 / 24** | **$1.7 \times 10^{-4}$** |
| **Cilostazol 0.5 uM vs. Cilostazol 5 uM** | Angiogenesis / Paracrine | **1.865** | 1.138 | **+0.738** `[0.33, 1.38]` | **21 / 24** | **$3.0 \times 10^{-5}$** |
| **Cilostazol 0.5 uM vs. Cilostazol 5 uM** | Ribosomal / Translation | **+1.330** | **-7.842** | **+8.657** `[7.09, 9.44]` | **22 / 24** | **$1.1 \times 10^{-6}$** |
| **Cilostazol 0.5 uM vs. Aspirin 0.5 uM** | Vascular Inflammation *(weak)* | 0.000 | 0.000 | -0.046 `[-0.20, 0.00]` | 7/24 (4 ties) | `0.023` |
| **Cilostazol 0.5 uM vs. Pentoxifylline 0.5 uM** | Vascular Inflammation *(null)* | 0.000 | 0.000 | -0.074 `[-0.33, +0.01]` | 8/24 (2 ties) | `0.200` (NS) |

### 2.3 Biopsy-Proven PAD Patients Only (`N = 6` Truly Independent PAD Patients)

| PAD Patient (`Pericyte_SMC`, 3-seed mean) | Cilostazol `0.5 uM` Angio | Pentoxifylline `0.5 uM` Angio | Aspirin `0.5 uM` Angio | Milrinone `0.5 uM` Angio | Cilostazol `5 uM` Angio | Cilostazol `0.5 uM` → `5 uM` Ribosomal |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GSE233882_PAD1` | **2.720** | 0.252 | 0.121 | 0.192 | 2.010 | `+2.73 → -3.81` |
| `GSE233882_PAD2` | **3.840** | 0.209 | 0.042 | 0.179 | 1.526 | `+1.62 → -7.38` |
| `GSE233882_PAD3` | **3.361** | 0.920 | 0.233 | 0.082 | 1.793 | `+1.39 → -9.43` |
| `GSE235143_PAD_1` | **1.782** | 0.282 | 0.781 | -0.312 | 0.498 | `+1.08 → 0.00` |
| `GSE235143_PAD_2` *(blunted)* | 0.321 | 0.581 | 0.132 | -0.057 | 1.187 | `+0.65 → -6.78` |
| `GSE235143_PAD_4` | **1.766** | 1.040 | 0.101 | -0.286 | 1.000 | `+0.66 → -5.72` |
| **PAD-Only Paired Wilcoxon (`N=6`)** | — | `5/6` ($p=0.063$) | **`6/6` ($p=0.031$)** | **`6/6` ($p=0.031$)** | `5/6` ($p=0.156$) | **`6/6` drop ($p=0.031$)** |

### 2.4 Negative-Tissue, Random-Shuffle & Pre-Registered MSigDB Hallmark Control (`v1.2.0`)

To rule out the critique that CellGemma is merely replaying a tissue-agnostic memorized Tahoe-100M drug prior (or that results depended on custom gene lists), [`negative_tissue_specificity.py`](negative_tissue_specificity.py) evaluated `Cilostazol 0.5 uM` vs. `Aspirin 0.5 uM` across **all 8 real cell types in `GSE235143` PAD muscle plus a randomly shuffled expression vector**, scored with **official pre-registered MSigDB Hallmark gene sets** (`HALLMARK_ANGIOGENESIS` and core `HALLMARK_HYPOXIA`):

| Cell Type (`GSE235143` PAD, `0.5 uM` Cilostazol) | Empirical `PDE3A` | Consensus Up Genes | Jaccard vs. SMC | MSigDB `HALLMARK_ANGIOGENESIS` | MSigDB `HALLMARK_HYPOXIA` | `VEGFA` Up | `ADM` Up |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Pericyte_SMC`** | **`0.2288`** | **`80`** | `1.000` | **`+1.024`** *(Asp: -0.07)* | **`+5.412`** *(Asp: +0.27)* | **`100%` (3/3)** | **`67%` (2/3)** |
| `FAP_Fibro` | `0.0143` | `11` | `0.022` | `+0.333` | `+1.765` | `33%` | `33%` |
| `Endothelium` | `0.0077` | `12` | `0.011` | `+0.333` *(Asp: +0.48)* | `+0.333` | `33%` | `0%` |
| `Macrophage` | `0.0045` | `31` | `0.168` | `-0.042` | `+0.860` | `33%` | `33%` |
| `Satellite` | `0.0067` | `8` | `0.035` | `+0.038` | `-0.278` | `0%` | `0%` |
| `B_cell` | `0.0123` | `4` | `0.024` | `+0.333` | `+0.654` | `33%` | `0%` |
| `Schwann` | `0.0036` | `3` | `0.025` | `+0.278` | `+0.598` | `33%` | `33%` |
| `T_NK` | `0.0033` | `3` | `0.012` | **`0.000`** | **`0.000`** | **`0%`** | **`0%`** |
| **`RANDOM_SHUFFLE`** | *shuffled* | `9` | `0.035` | **`0.000`** | `+0.642` | **`0%`** | `33%` |

CellGemma's cilostazol response is strongly **cell-state-specific**: non-SMC muscle/immune controls and the random-shuffled vector produced only `3–12` consensus genes (`Jaccard 0.01–0.035` vs. `Pericyte_SMC`) and `0.00–0.33` on MSigDB `HALLMARK_ANGIOGENESIS`, whereas **`Pericyte_SMC`—the single `PDE3A`-enriched cell type in human PAD muscle (16–70× over all 7 other cell types)—activated 80 consensus genes, MSigDB `HALLMARK_ANGIOGENESIS = +1.024`, MSigDB `HALLMARK_HYPOXIA = +5.412`, and `3/3` `VEGFA` induction.**

---

## 3. Honest Limitations & Null Results

1. **In-silico $p$-values ≠ clinical proof:** Donor-paired tests evaluate whether CellGemma responds consistently across independent human baseline transcriptomes—not whether living patients respond.
2. **Genetic `PDE3A` knockdown did not phenocopy cilostazol's `VEGFA` burst in CellGemma:** CRISPR knockdown prompts for `PDE3A`, `PDE3B`, and `SLC29A1` on `GSE235143` PAD `Pericyte_SMC` yielded `angio_rw = -0.16`, `+0.01`, and `+0.33` (sharing `+RBPJ`, `-FOS`, `-AHNAK` with cilostazol `0.5 uM`). Likely reflects `0.00` baseline `PDE3A` in K562 (CRISPR training line) and/or cilostazol polypharmacology—making a wet-lab `PDE3A` knockdown rescue essential.
3. **Weak donor-level anti-inflammatory signal & ribosomal confounding of raw reversal:** Unlike the angiogenesis and contractile signals, vascular inflammation suppression was weak/null across the 24 donors (`p=0.20` vs. pentoxifylline), and raw transcriptome-wide PAD reversal scores were heavily confounded by global ribosomal suppression (`5 uM` cilostazol and pentoxifylline scored higher on raw reversal simply by crushing ribosomal genes).
4. **Cancer-line training prior:** Tahoe-100M is derived from cancer cell lines; mRNA predictions require protein and functional validation in primary human vascular cells.

---

## 4. Call for Bench Collaborators — Proposed 2-Week Validation Experiment

1. **Model system:** Primary human skeletal muscle VSMCs + human skeletal muscle microvascular ECs (co-culture & VSMC-conditioned media vs. EC monoculture) under mild physiological hypoxia (`1–2% O2`).
2. **Dose-response & comparators:** Unbound (free) **cilostazol at `0.02`, `0.05`, `0.2`, `0.5`, `2`, and `10 uM`** (protein-adjusted media) vs. **pentoxifylline**, **milrinone**, and **DMSO vehicle** (24–72 h).
3. **Readouts:** Secreted **VEGF-A** & **adrenomedullin (ADM)** ELISA, **EC tube formation / 3D bead sprouting**, VSMC contractile markers (`SMTN`, `MYH11`, `ACTA2`) vs. translation/viability markers across `0.05–10 uM`, and **`PDE3A` siRNA/CRISPRi knockdown rescue** in VSMCs ± cilostazol.
