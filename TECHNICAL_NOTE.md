# In Silico Perturbation Modeling with CellGemma Identifies a PDE3A+ VSMC/Pericyte Paracrine Angiogenesis Axis and Low-Micromolar Delivery Window for Cilostazol in Peripheral Artery Disease

**Date:** December 1, 2026  
**DOI:** [10.5281/zenodo.24737086](https://doi.org/10.5281/zenodo.24737086)  
**Status:** Open Hypothesis & Computational Technical Note (Wet-Lab Validation Sought)  
**Model:** Google DeepMind `google/cellgemma-e4b` (Gemma 4 E4B biological foundation model + Tahoe `ExpressionDecoder`)  
**Human Datasets:** Human Skeletal Muscle Ageing Atlas (19,317 cells), `GSE235143` (106,257 human PAD/control gastrocnemius cells), `GSE233882` (57,584 human PAD/control skeletal muscle nuclei), `GSE120642` (51 bulk human gastrocnemius samples: 15 Healthy, 20 Claudicant, 16 CLI)

---

## Abstract

Cilostazol is the only pharmacologic therapy with consistent clinical efficacy for improving pain-free and maximal walking distance in intermittent claudication (peripheral artery disease, PAD), yet its delayed clinical benefit (weeks to months) is poorly explained by acute antiplatelet or vasodilatory mechanisms alone. We hypothesized that cilostazol may promote angiogenesis or collateral remodeling in responsive PAD patients, and that systemic oral delivery—limited by 95–98% plasma-protein binding, poor ischemic limb inflow, and cardiac PDE3 toxicity—may under-deliver drug to the target tissue.

Combining empirical analysis of three independent human skeletal muscle single-cell atlases with control-subtracted local perturbation screens using Google DeepMind's **CellGemma** (`google/cellgemma-e4b`, 278 total GPU runs across 2 independent PAD cohorts and matched clinical comparators), we report three primary findings:

1. **Empirical human target asymmetry (independent of AI):** Across all three human skeletal muscle cohorts, **`PDE3A` (cilostazol's primary molecular target) is 30–147× more highly expressed in vascular smooth muscle cells (VSMCs) and pericytes than in capillary or arteriolar endothelial cells**, and remains preserved in PAD biopsies even as `VEGFA`, `ADM`, `EPAS1` (HIF-2α), `KDR`, and `APLNR` decline.
2. **Control-subtracted PAD disease reversal & paracrine angiogenesis:** On real human PAD `Pericyte_SMC` profiles (`GSE235143`, `N=5` replicates), cilostazol at **`0.5 uM` free drug** significantly outperformed **pentoxifylline** (the other FDA-approved claudication drug), **aspirin**, and **milrinone** on empirical PAD disease reversal (`+1.59` vs. `+0.11` pentoxifylline, $p = 0.0079$; `-0.35` aspirin, $p = 0.0079$; `-0.97` milrinone, $p = 0.0119$), paracrine angiogenesis (`+2.28` vs. `+0.03` aspirin, $p = 0.0449$), and VSMC contractile preservation (`+0.56` vs. `-0.03` aspirin, $p = 0.0406$). Strictly control-subtracted cilostazol-specific genes (`58/61` up, `14/18` down) included **`+VEGFA`, `+ITGB1`, `+SMTN`, `+MYH9`, `+RBPJ`, `+P4HA1`, `+HK2`, `-FOS`, `-FOSB`**, directly reversing empirical single-cell (`GSE235143`) and bulk claudication (`GSE120642`) deficits. The angiogenic advantage over aspirin and pentoxifylline replicated cleanly in a second independent human PAD cohort (**`GSE233882`**, $p = 0.0079$ in both `Pericyte_SMC` and `Endothelial` cells).
3. **Biphasic free-drug delivery window & patient heterogeneity:** Rather than favoring a high-dose local bolus (`5–50 uM`), which collapsed angiogenic signaling and induced broad ribosomal/translational suppression (`-3.90` at `5 uM`), the optimal signal sat in a tight **`0.05–0.5 uM` sustained free-drug window**. Individual PAD patient biopsies separated into strong responders (high baseline `PDE3A` or severe `VEGFA` depletion / `ATF3` stress) versus a blunted responder (`GSM7495924_PAD`).

Crucially, genetic `PDE3A` knockdown in CellGemma did **not** phenocopy cilostazol's `VEGFA`/`ADM` burst (likely reflecting zero baseline `PDE3A` in K562 CRISPR training data and/or cilostazol polypharmacology), underscoring the need for a direct wet-lab **VSMC + EC co-culture dose-response and `PDE3A`-knockdown rescue experiment**. All code, summary statistics, and protocols are released openly to invite bench collaborators.

---

## 1. Clinical Rationale

- **Clinical puzzle:** In intermittent claudication, cilostazol (100 mg BID) takes **4–12 weeks** to reach peak walking-distance benefit, outlasting acute platelet inhibition and suggesting structural microvascular or collateral adaptation.
- **Pharmacokinetic bottleneck:** Oral cilostazol is **95–98% bound to plasma proteins (primarily albumin)**. Although total peak plasma concentrations reach `~2–3 uM`, **unbound (free) plasma drug is only `~0.05–0.15 uM`**—and free interstitial concentration in poorly perfused ischemic calf muscle during dosing troughs is likely lower. Escalating systemic oral dosing is blocked by cilostazol's FDA black-box warning in heart failure (cardiac PDE3-mediated arrhythmia/mortality risk).
- **Hypothesis:** Cilostazol can drive pro-angiogenic remodeling in responsive PAD skeletal muscle if **sustained free local tissue exposure** is optimized—and CellGemma provides a fast, open-weights in silico screen to test which vascular cell compartment, dose window, and patient baseline state respond.

---

## 2. Methods

### 2.1 Human Skeletal Muscle Single-Cell & Bulk Datasets
1. **Human Skeletal Muscle Ageing Atlas — Endothelium & SMC** (CZ CELLxGENE; 19,317 whole cells across 12 donors aged 15–75): `Cap`, `Cap-CCL2+`, `Arteriole`, `SMC`, `SMC-CCL2+`, `Pericyte`.
2. **PAD Cohort 1 (`GSE235143`):** 106,257 human gastrocnemius cells (59,588 PAD claudication vs. 46,669 non-PAD controls across 11 libraries; 6,868 PAD `Pericyte_SMC`, 6,170 PAD `Endothelium`).
3. **PAD Cohort 2 (`GSE233882`):** 57,584 human skeletal muscle nuclei (36,067 PAD vs. 21,517 non-PAD controls; `Pericyte_SMC` and `Endothelial` compartments).
4. **Bulk PAD Cohort (`GSE120642`):** 51 human gastrocnemius TMM-CPM profiles (15 Healthy Adults `HA`, 20 Intermittent Claudicants `IC`, 16 Critical Limb Ischemia `CLI`).

### 2.2 CellGemma Preprocessing & Inference
- Raw UMI counts were summed per pseudobulk group, aligned to the `tahoe` 19,720 protein-coding gene panel (`19,043/19,720` matched in Ageing Atlas; `17,939/19,720` matched in `GSE235143`), library-size normalized to the exact Tahoe control median sum (`1,543.0`), and `log1p`-transformed.
- **Two-stage inference:** `google/cellgemma-e4b` (`bfloat16`, `temperature=0.7`, `do_sample=True`, `max_new_tokens=512`, `N=5` independent replicates for all primary comparator arms, `N=3` for per-patient arms) followed by the `tahoe` `ExpressionDecoder`.
- **Native dose grid & clinical comparators:** Because cilostazol is directly included in Tahoe-100M (screened at `0.05`, `0.5`, and `5 uM`), primary kill-tests were restricted strictly to Tahoe-native tiers (`0.05`, `0.5`, `5 uM`) comparing:
  - **Cilostazol** (`O=C1CCc2c(N1)ccc(c2)OCCCCc1nnnn1C1CCCCC1`)
  - **Pentoxifylline** (`CN1C=NC2=C1C(=O)N(CCCCC(=O)C)C(=O)N2C`) — clinically weak claudication comparator
  - **Aspirin** (`CC(=O)Oc1ccccc1C(=O)O`) — non-PDE3 antiplatelet negative control
  - **Milrinone** (`Cc1[nH]c(=O)c(C#N)cc1-c1ccncc1`) — selective PDE3 comparator
- **Scoring & control subtraction:** Pathway scores used rank-weighted residual differential gene counts (`sum 1/(1 + rank/25)` for `+GENE` minus `-GENE`). Empirical PAD disease-reversal scores rewarded predicted upregulation of PAD-downregulated genes and downregulation of PAD-upregulated genes, weighted by rank and empirical `|logFC|`. Strictly cilostazol-specific genes required `>=3/5` replicates in cilostazol AND `<=1/5` in aspirin AND `<=1/5` in pentoxifylline. Group comparisons used two-sided Mann–Whitney U tests.

---

## 3. Results

![Summary Figure](figures/cilostazol_pad_summary.png)

### 3.1 Empirical Human Muscle `PDE3A` Asymmetry (3 Independent Cohorts)
Before any perturbation modeling, raw human skeletal muscle single-cell data showed a striking compartment split:

| Cohort | Population | `Pericyte_SMC` / VSMC `PDE3A` | Capillary / Vascular EC `PDE3A` | Ratio (SMC : EC) |
| --- | --- | :---: | :---: | :---: |
| Human Muscle Ageing Atlas (19k cells) | Healthy (15–75 yo) | `0.147` | `0.0010` | **~147×** |
| `GSE235143` (106k cells) | PAD Claudication | `0.218` | `0.0074` | **~30×** |
| `GSE233882` (58k nuclei) | PAD Claudication | `0.743` | `0.0197` | **~38×** |

In `GSE235143`, `PDE3A` was completely preserved in PAD `Pericyte_SMC` (`0.2183` PAD vs. `0.2181` CTL), whereas PAD biopsies were depleted in **`VEGFA`** (`-30%` in `Pericyte_SMC`), **`ADM`** (`-36%` in `Endothelium`), **`EPAS1`**, **`KDR`**, and **`APLNR`**. In `GSE233882`, `PDE3A` again remained intact in PAD `Pericyte_SMC` (`0.743` vs. `0.797`), while `SLC29A1` (ENT1) fell 13× (`0.147 → 0.012`).

### 3.2 Control-Subtracted PAD Kill-Test (`GSE235143`, `N=5` Replicates)
At **`0.5 uM` free drug** in PAD `Pericyte_SMC`:

| Metric | Cilostazol | Pentoxifylline | Aspirin | Milrinone | Mann–Whitney U $p$ (Cilo vs. Comp) |
| --- | :---: | :---: | :---: | :---: | --- |
| PAD Disease Reversal (`GSE235143`, 1,804 genes) | **+1.592** | +0.105 | -0.346 | -0.968 | **$p=0.0079$** (Asp, Pentox); **$p=0.0119$** (Mil) |
| Bulk Claudication Reversal (`GSE120642` IC vs. HA) | **+1.164** | +0.572 | -0.640 | +0.502 | $p=0.0556$ (Asp) |
| Angiogenesis / Paracrine Score | **+2.275** | +0.138 | +0.027 | -0.034 | **$p=0.0449$** (Asp); **$p=0.0259$** (Mil) |
| VSMC Contractile Preservation | **+0.555** | +0.276 | -0.032 | -0.192 | **$p=0.0406$** (Asp); **$p=0.0259$** (Mil) |
| Apelin / PAD Axis Score | **+0.739** | -0.151 | +0.032 | -0.089 | **$p=0.0449$** (Pentox); $p=0.0597$ (Mil) |

- **Strict control subtraction:** At `0.05 uM`, `83/84` up and `80/80` down consensus genes were strictly cilostazol-specific; at `0.5 uM`, `58/61` up and `14/18` down were strictly cilostazol-specific—including **`+VEGFA`, `+ITGB1`, `+SMTN`, `+MYH9`, `+RBPJ`, `+P4HA1`, `+HK2`, `+LDHA`, `+BNIP3`, `-FOS`, `-FOSB`, `-VCL`, `-ARHGAP24`**.
- **PAD `Endothelium` (`GSE235143`):** Cilostazol also outperformed pentoxifylline and milrinone on angiogenesis at `0.05 uM` (`+1.16` vs. `-0.09`, $p=0.0095$) and `0.5 uM` (`+0.97` vs. `-0.11`, $p=0.0259$), with `VEGFA` and `SMTN` strictly cilostazol-specific at `0.5 uM`.

### 3.3 Independent PAD Cohort Replication (`GSE233882`, `N=5` Replicates)
In the second independent PAD cohort (`GSE233882`), cilostazol strongly replicated its angiogenic and Apelin/PAD-axis advantage over both aspirin and pentoxifylline:
- **`Pericyte_SMC` (`0.05 uM` / `0.5 uM`):** Angiogenesis **`+5.09` / `+3.84`** vs. Aspirin `+0.16` / `+0.10` (**$p=0.0079$**) and Pentoxifylline `+1.84` / `+0.56` (**$p=0.0079$ / $0.0119$**).
- **`Endothelial` (`0.05 uM` / `0.5 uM`):** Angiogenesis **`+4.98` / `+2.81`** vs. Aspirin `-0.01` / `-0.24` (**$p=0.0079$**) and Pentoxifylline `+1.45` / `+0.07` (**$p=0.0079$ / $0.0112$**).

### 3.4 Biphasic Delivery Window & Patient Stratification
- **Biphasic dose curve:** In `GSE235143` PAD `Pericyte_SMC`, cilostazol-specific angiogenesis peaked at `0.05–0.5 uM` (`+3.35`, `+2.28`) and collapsed at `5 uM` (`+0.64`) alongside intensified ribosomal/translational suppression (`-3.90` at `5 uM` vs. `-1.04` at `0.5 uM`). In the Ageing Atlas extended sweep (`10–50 uM`), endothelial angiogenesis dropped to `0.00` while ribosomal shutdown persisted. Thus, **sustained local free exposure (`~0.2–0.5 uM`)—not a high-concentration bolus—is the predicted therapeutic window.**
- **Patient-level heterogeneity (`GSE235143`):** Every individual PAD `Pericyte_SMC` biopsy showed higher disease reversal (`+1.76` to `+3.57`) than healthy Control biopsies (`+1.64` to `+1.83`). Strongest responders (`GSM7495928/29` and `GSM7495918/19`, consensus up: `VEGFA, ADM, MMP2, ITGB1, HK2, BNIP3, ERO1A`) had either the highest baseline `PDE3A` (`0.298`) or the deepest baseline `VEGFA` depletion / `ATF3` stress (`0.047` VEGFA, `1.37` ATF3), whereas `GSM7495924_PAD` (highest baseline `VEGFA` among PAD samples) was blunted (`0.000` at `5 uM`).

---

## 4. Honest Limitations & Null Results

1. **Genetic `PDE3A` knockdown did not phenocopy cilostazol's `VEGFA` burst in CellGemma:** Running CRISPR knockdown prompts for `PDE3A`, `PDE3B`, and `SLC29A1` (ENT1) on `GSE235143` PAD `Pericyte_SMC` (`N=5` each) yielded `angio_rw = -0.16` (`PDE3A_KD`), `+0.01` (`PDE3B_KD`), and `+0.33` (`SLC29A1_KD`), though `PDE3A_KD` did share `+RBPJ`, `-FOS`, and `-AHNAK` with cilostazol `0.5 uM`. Two plausible explanations: (a) K562 (the CRISPRi training context) has `0.00` baseline `PDE3A`, limiting CRISPR knockdown generalization for `PDE3A`, and/or (b) cilostazol's predicted `VEGFA` shift involves polypharmacology beyond simple `PDE3A` mRNA depletion. **This makes a wet-lab `PDE3A` knockdown rescue essential.**
2. **Cancer-line training prior (`5 uM` Aspirin confounder):** CellGemma's small-molecule fine-tuning (Tahoe-100M) is derived from cancer cell lines. At `5 uM`, aspirin also triggered a non-specific `ADM/BNIP3/VEGFA` prior in PAD SMCs—confirming that matched negative controls at identical doses are mandatory whenever applying foundation models to primary human tissues.
3. **In silico mRNA ≠ clinical proof:** CellGemma predicts pseudobulked mRNA shifts, not protein secretion, capillary sprouting, shear-induced arteriogenesis, or walking distance.

---

## 5. Call for Bench Collaborators — Proposed 2-Week Validation Experiment

We are seeking a **vascular biology / PAD wet-lab partner** to directly test or falsify this hypothesis:

1. **Model system:** Primary human skeletal muscle VSMCs + human skeletal muscle microvascular endothelial cells (co-culture and VSMC-conditioned media vs. EC monoculture) under mild physiological hypoxia (`1–2% O2`, mimicking intermittent claudication muscle).
2. **Dose-response & comparators:** Unbound (free) **cilostazol at `0.02`, `0.05`, `0.2`, `0.5`, `2`, and `10 uM`** (protein-adjusted media) vs. **pentoxifylline**, **milrinone**, and **DMSO vehicle** (24–72 h).
3. **Readouts:**
   - Secreted **VEGF-A** and **adrenomedullin (ADM)** protein (ELISA) in VSMC vs. EC supernatants
   - **Endothelial tube formation / 3D fibrin bead sprouting** driven by cilostazol-treated VSMC conditioned media
   - **VSMC contractile markers** (`SMTN`, `MYH11`, `ACTA2`) vs. translation/viability markers across `0.05–10 uM`
   - **Mechanistic rescue:** `PDE3A` siRNA/CRISPRi in VSMCs ± cilostazol (testing whether the angiogenic response is strictly PDE3A-dependent or polypharmacologic).

---

## Reproducibility

- Core model wrapper: [`cellgemma.py`](cellgemma.py)
- Ageing Atlas study: [`cilostazol_vascular_study.py`](cilostazol_vascular_study.py)
- PAD kill-test (`GSE235143` + `GSE120642`): [`pad_cilostazol_killtest.py`](pad_cilostazol_killtest.py)
- Replication & genetic KD sanity check (`GSE233882` + `PDE3A`/`PDE3B`/`SLC29A1`): [`pad_sanity_check.py`](pad_sanity_check.py)
- Figure script: [`generate_figures.py`](generate_figures.py)
- Summary CSV tables: [`results/`](results/)
