# EEG-ADHD Classification (v2) — Fold 1 Detailed Report

## 1. Fold 1 Experimental Setup
- **Dataset Archive:** `data/eeg_adhd/v2/eeg_adhd_logpsd_15s_n4.{npz,mat}` (`121` subjects, `19` standard 10–20 EEG channels at `128 Hz`, `4` non-overlapping `15s` epochs/subject, log10-PSD in `[0.5, 60] Hz` → covariate matrix shape `19 × 893`).
- **Fold 1 Partition (strictly subject-grouped & class-stratified, zero subject overlap):**
  - **Outer Train + Val:** `97` subjects / `388` epochs (`196` ADHD, `192` Control)
  - **Outer Test:** `24` subjects / `96` epochs (`48` ADHD, `48` Control)
- **Protocol:** Non-staged joint hyperparameter search selecting by mean inner 3-fold subject-grouped epoch-level `val_au_roc` (strict train-only standardization on every inner and outer fold), followed by refit on the full `97`-subject outer train+val split and evaluation on the `24` unseen test subjects at both **epoch** and **subject** (mean predicted probability over 4 epochs) levels.
- **Source Data & Plots:** `eeg_adhd/results/v2/eeg_adhd_cv5_v2_combined.csv` and `eeg_adhd/notebooks/0.04-v2_eeg_adhd_cv5_comparison_report.ipynb`.

---

## 2. Classification Performance on Fold 1 (All 9 Models)

| Model | Inner 3-Fold Val AU-ROC | Ep Acc | Ep AU-ROC | Ep F1 | Subj Acc | Subj AU-ROC | Subj F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SRT-GMLM-SparseFused** | **0.8569** | 0.8229 | 0.9080 | 0.8247 | **0.9583** | **1.0000** | **0.9600** |
| **Sparse-CP-GLM** *(MATLAB)* | 0.7908 | **0.8333** | **0.9193** | **0.8333** | **0.9583** | **1.0000** | **0.9600** |
| **Vectorized-ElasticNet** | 0.8238 | 0.7917 | 0.8963 | 0.8077 | 0.7917 | 0.9167 | 0.8148 |
| **RT-GMLM** | 0.7724 | 0.7917 | 0.8663 | 0.7917 | 0.8333 | 0.9028 | 0.8333 |
| **SRT-GMLM** | 0.8325 | 0.7812 | 0.8542 | 0.7835 | 0.7917 | 0.8819 | 0.8000 |
| **Ridge-CP-GLM** *(MATLAB)* | 0.7599 | 0.7708 | 0.8559 | 0.7755 | 0.8333 | 0.8750 | 0.8333 |
| **Tucker-GMLM** | 0.7637 | 0.8125 | 0.8160 | 0.8302 | 0.8333 | 0.8403 | 0.8462 |
| **MatrixReg** *(MATLAB)* | 0.7700 | 0.7604 | 0.8216 | 0.7579 | 0.7917 | 0.8403 | 0.8000 |
| **SRT-GMLM-Fused** | 0.8028 | 0.7604 | 0.7752 | 0.7890 | 0.7500 | 0.7708 | 0.7857 |

*(Balanced accuracy equals standard accuracy on Fold 1 because the test fold is exactly 50/50 balanced: 12 ADHD / 12 Control subjects, 48 / 48 epochs.)*

### Performance Highlights
- **Perfect subject-level ranking (`AU-ROC = 1.0000`, `23 / 24 = 95.83%` subject accuracy, `F1 = 0.9600`):** Both **`SRT-GMLM-SparseFused`** and MATLAB **`Sparse-CP-GLM`** clearly outperform `Vectorized-ElasticNet` (`79.17%` subject accuracy, `0.9167` subject AU-ROC) and all dense/unregularized tensor models on subject-level diagnosis.
- **Highest inner-CV validation score:** `SRT-GMLM-SparseFused` achieved the top inner 3-fold validation AU-ROC (`0.8569`) across all 9 models.
- **Structured sparsity vs. unregularized / dense low-rank models:** Adding sparse+fused regularization on `U_2` (`SRT-GMLM-SparseFused`) lifts Fold 1 epoch AU-ROC by `+0.092` over `Tucker-GMLM`, `+0.042` over `RT-GMLM`, `+0.054` over `SRT-GMLM` (L1 only), and `+0.133` over `SRT-GMLM-Fused` (TV only).

---

## 3. Selected Hyperparameters & Learned Factor Structure (Fold 1)

| Model | Trials | Rank | `tau` | `lda_1` | `lda_2` | Extra HP | Active Ch (`/19`) | `U_2` nnz | `U_2` Active Bins (`/893`) | `U_2` TV Ratio | `U_2` Fused % | `B` nnz |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **SRT-GMLM-SparseFused** | 80 | 2 | `3.57e-3` | `0.0519` | `0.0863` | `α = 0.521` | 6 | `0.022` | 39 | `0.560` | `99.3%` | `0.014` |
| **SRT-GMLM-Fused** | 75 | 8 | `5.00` | `0.200` | `0.050` | — | 8 | `0.968` | 893 | `0.016` | `95.2%` | `0.419` |
| **SRT-GMLM** | 75 | 3 | `0.201` | `0.0353` | `0.0211` | — | 5 | `0.011` | 29 | `1.906` | `97.9%` | `0.009` |
| **RT-GMLM** | 70 | 2 | `2.07e-5` | `0` | `0` | — | 19 | `0.978` | 892 | `0.575` | `5.4%` | `1.000` |
| **Tucker-GMLM** | 10 | 3 | `0` | `0` | `0` | — | 19 | `0.969` | 893 | `0.395` | `7.2%` | `1.000` |
| **MatrixReg** | 18 | 2 | `0` | `622.5` | `622.5` | nuclear | 19 | `0.979` | 891 | `0.120` | `22.9%` | `0.960` |
| **Sparse-CP-GLM** | 72 | 8 | `0` | `0.060` | `0.060` | `enet=1` | 3 | `0.001` | 7 | `1.750` | `99.8%` | `0.0006` |
| **Ridge-CP-GLM** | 64 | 3 | `0.050` | `0` | `0` | `enet=2` | 19 | `0.966` | 893 | `0.447` | `8.0%` | `0.999` |
| **Vectorized-ElasticNet** | 40 | — | `0` | — | — | `C=0.0452, l1r=0.870` | — | — | — | — | — | `0.009` |

---

## 4. Interpretability Deep-Dive: `SRT-GMLM-SparseFused` on Fold 1 (`r = 2`)

With only **6 active EEG channels** and **39 active frequency bins** (`1.38%` nonzero entries in $\hat{B}$), `SRT-GMLM-SparseFused` learns two clean, disjoint orthonormal spatial factors paired with two compact spectral components (core $C = \begin{bmatrix} 1.382 & -0.127 \\ -1.121 & 0.812 \end{bmatrix}$, intercept $b_0 = -0.117$):

- **Spatial Mode ($U_1$, 6/19 channels active):**
  - **Component 1 (`U_1[:, 0]`, $\|C[0,:]\|_2 = 1.388$):** `Fz (Frontal): +0.985`, `C3 (Central): -0.130`, `P4 (Parietal): -0.113` — heavily concentrated on **midline frontal (`Fz`)**, the canonical clinical EEG electrode for ADHD theta/beta biomarkers.
  - **Component 2 (`U_1[:, 1]`, $\|C[1,:]\|_2 = 1.385$):** `Fp1 (Frontal): -0.690`, `O1 (Occipital): +0.685`, `P7 (Parietal): +0.234` — captures a clean **left fronto-occipital / parieto-occipital contrast**.
- **Spectral Mode ($U_2(f)$, 39/893 frequency bins active, `TV ratio = 0.560` vs. `1.906` for L1-only `SRT-GMLM`):**
  - **Component 2 (`U_2[:, 1]`, $\|C[:,1]\|_2 = 0.822$):** `100%` of energy localized in **3 contiguous Theta bins (`5.93–6.07 Hz`, peak `-0.577` at `6.00 Hz`)** — directly reflecting ADHD frontal-theta activity.
  - **Component 1 (`U_2[:, 0]`, $\|C[:,0]\|_2 = 1.780$):** `100%` of energy localized in high-Gamma **`35.20–49.47 Hz` (peak `-0.498` at `49.40 Hz`)**, with negligible sub-`0.004` weights in Theta/Beta.
  - **Diagnostic Note on `~49.4 Hz`:** Because this ADHD EEG dataset was recorded in a 50 Hz AC mains environment (Iran) and PSD features were extracted over `[0.5, 60] Hz` without a 50 Hz notch filter, the dominant `49.4 Hz` loading likely reflects residual power-line / upper-band artifact rather than pure cortical gamma. Applying a `50 Hz` notch filter or capping `fmax = 45 Hz` is a worthwhile follow-up check if strict physiological interpretability is required.
