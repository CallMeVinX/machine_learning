# Proyek Machine Learning: Prediksi Persetujuan Pinjaman (Loan Approval)
**Executive Technical Report & Milestone Documentation (Tim: Alvin, James, Vera)**

Repositori ini memuat dokumentasi teknis, perbaikan metodologis pasca-UTS, serta implementasi lengkap **Milestone 1 hingga Milestone 7 (Final Project)** untuk permasalahan klasifikasi biner persetujuan kredit (*Loan Approval*). Seluruh eksperimen dapat direproduksi secara langsung melalui notebook utama: [machinelearning.ipynb](machinelearning.ipynb).

---

## Ringkasan Perbaikan Metodologis Pasca-UTS
Sebagai tindak lanjut evaluasi UTS, proyek ini telah direvisi secara menyeluruh pada lima aspek kritis:
1. **Validitas Eksperimen (*Strict Test-Set Isolation*):** *Hold-out test set* (`X_test_LOCKED`, 20% / 10.400 sampel) **dikunci sepenuhnya** dan tidak digunakan dalam pemilihan model, *Permutation Feature Importance*, *Error Analysis*, maupun perbandingan kandidat Milestone 1–2. Seluruh pengembangan dilakukan murni pada data latih (`X_train`, 41.600 sampel) menggunakan *Stratified 5-Fold Cross-Validation* dan *Out-of-Fold* (OOF).
2. **Pemahaman Overfitting yang Konsisten:** Analisis tidak lagi menyimpulkan bebas *overfitting* hanya dari *Accuracy*. Baik *Train vs Val ROC-AUC* maupun *Learning/Validation Curve* disajikan berdampingan, membuktikan bahwa `Random Forest (max_depth=12)` mengalami *overfitting* probabilitas (`Gap ROC-AUC = 0.155`) meskipun `Gap Accuracy` hanya `0.002`.
3. **Justifikasi Matematis & Eksperimental *Feature Engineering*:** Rumus cicilan bulanan diperbaiki menggunakan **rumus anuitas standar perbankan (EMI)** dan kontribusi fitur diuji secara empiris (*Original 25 fitur* vs *Original + FE 34 fitur*) pada 5-Fold CV.
4. **Analisis Berbasis Bukti (*Anti-Overclaim*):** Klaim bahwa *Permutation Importance ≈ 0* membuktikan model bebas bias telah dihapus dan diganti dengan **Audit Disparitas Subgrup** pada OOF `X_train` yang menunjukkan adanya selisih performa antar subgrup `Gender` dan `Marital_Status`.
5. **Ketelitian Dokumentasi:** Seluruh angka pada tabel dan interpretasi di `README.md` dan `machinelearning.ipynb` disinkronkan 100% langsung dari eksekusi aktual notebook.

---

## Daftar Isi Dokumentasi
1. [Karakteristik & Ringkasan Dataset (Data Understanding)](#1-karakteristik--ringkasan-dataset-data-understanding)
2. [Temuan Eksplorasi Data (EDA) & Kualitas Data](#2-temuan-eksplorasi-data-eda--kualitas-data)
3. [Protokol Validitas Eksperimen & Desain Preprocessing](#3-protokol-validitas-eksperimen--desain-preprocessing)
4. [Feature Engineering: Validasi Matematis & Uji Kontribusi Eksperimental](#4-feature-engineering-validasi-matematis--uji-kontribusi-eksperimental)
5. [Ringkasan Eksperimen Awal (Milestone 1 — Stratified 5-Fold CV)](#5-ringkasan-eksperimen-awal-milestone-1--stratified-5-fold-cv)
6. [Diagnosis Model Mendalam: Leakage, PFI, Overfitting, Error Analysis, & Fairness](#6-diagnosis-model-mendalam-leakage-pfi-overfitting-error-analysis--fairness)
7. [Laporan Milestone 2 (Pertemuan 9): Pengembangan Model & Eksperimen Komparatif](#7-laporan-milestone-2-pertemuan-9-pengembangan-model--eksperimen-komparatif)
8. [Laporan Milestone 3 (Pertemuan 10): Feature Analysis, Feature Engineering, & Feature Selection](#8-laporan-milestone-3-pertemuan-10-feature-analysis-feature-engineering--feature-selection)
9. [Laporan Milestone 4 (Pertemuan 11): Pengembangan Model & Representasi Data Lanjutan](#9-laporan-milestone-4-pertemuan-11-pengembangan-model--representasi-data-lanjutan)
10. [Laporan Milestone 5: Evaluasi Diagnostik Mendalam](#10-laporan-milestone-5-evaluasi-diagnostik-mendalam)
11. [Laporan Milestone 6: Hyperparameter Tuning & Final Model Selection](#11-laporan-milestone-6-hyperparameter-tuning--final-model-selection)
12. [Laporan Milestone 7: Final Blind Hold-Out Evaluation, Explainability, & Reproducibility](#12-laporan-milestone-7-final-blind-hold-out-evaluation-explainability--reproducibility)

---

## 1. Karakteristik & Ringkasan Dataset (Data Understanding)

* **File Sumber:** `Loan Dataset.csv`
* **Dimensi Awal:** 52.000 baris observasi dan 27 kolom (1 ID `Applicant_ID`, 1 target `Loan_Approval_Status`, dan 25 fitur awal; menjadi 34 fitur setelah 9 fitur rekayasa, dan 53 fitur setelah *one-hot encoding*).
* **Distribusi Target (`Loan_Approval_Status`):**
  * **Kelas 1 (Disetujui / Approved):** 33.366 sampel (**64.17%**)
  * **Kelas 0 (Ditolak / Rejected):** 18.634 sampel (**35.83%**)
  * **Rasio Ketimpangan:** ~1.79 : 1 (*Mild Imbalance*).

---

## 2. Temuan Eksplorasi Data (EDA) & Kualitas Data

1. **Driver Utama Persetujuan Kredit (Korelasi Pearson):**
   * `Credit_Score` ($r = 0.617$), `Loan_Amount_Requested` ($r = 0.508$), dan `Annual_Income` ($r = 0.472$) merupakan prediktor positif terkuat, sedangkan `Age` ($r = -0.184$) berkorelasi negatif.
   * Terdapat multikolinearitas tinggi antara `Loan_Amount_Requested` dan `Annual_Income` ($r = 0.849$) serta antara `Credit_Score` dan `Loan_Amount_Requested` ($r = 0.703$).
2. **Kelengkapan Teknis & Outlier:**
   * 0 *missing value*, 0 baris duplikat penuh, dan 52.000 `Applicant_ID` unik (dieliminasi dari matriks fitur).
   * Outlier IQR (1.5x) terdeteksi pada `Age` (> 66 tahun: 862 baris / 1.66%) dan `Loan_Amount_Requested` (> 39.110: 896 baris / 1.72%).
   * Terdapat 2 observasi dengan `Total_Existing_Loan_Amount == 0` dan 1 observasi dengan `Outstanding_Debt == 0`, sedangkan `Annual_Income` minimum adalah `20.009`.
3. **Anomali Logika Bisnis (Indikasi Kuat Data Sintetis):**
   * 17.350 dari 17.350 pemohon (100%) dengan `Existing_Loans == 0` tercatat memiliki saldo utang atau plafon pinjaman aktif.
   * 15.618 baris (30.03%) memiliki `Outstanding_Debt > Total_Existing_Loan_Amount`.
   * 4.836 baris (9.30%) mengalami defisit arus kas tahunan (`Monthly_Expenses * 12 > Annual_Income`).
   * 10.376 dari 10.376 pemohon (100%) berstatus `Unemployed` tercatat memiliki `Occupation_Type` formal (*Salaried*, *Professional*, *Business*).

---

## 3. Protokol Validitas Eksperimen & Desain Preprocessing

```text
                       DATASET UTUH (52.000 Sampel)
                                    │
                ┌───────────────────┴───────────────────┐
                ▼ (Stratified Split 80%)                ▼ (Stratified Hold-out 20%)
        X_train (41.600 Sampel)                 X_test_LOCKED (10.400 Sampel)
        [Seluruh Pengembangan M1 & M2]          [DIKUNCI — Tidak Disentuh hingga Evaluasi Final]
                │
    ┌───────────┴───────────┐
    ▼ Stratified 5-Fold CV  ▼
 ┌───────┬───────┬───────┬───────┬───────┐
 │Fold 1 │Fold 2 │Fold 3 │Fold 4 │Fold 5 │
 └───────┴───────┴───────┴───────┴───────┘
    ├─ 4 Folds: Pipeline (Imputer + Scaler/OHE) FIT + Classifier FIT
    └─ 1 Fold : Pipeline TRANSFORM + Validation & Out-of-Fold (OOF)
```

* **Arsitektur `ColumnTransformer` (di dalam `Pipeline` Scikit-Learn):**
  * **Numerik:** `SimpleImputer(strategy='median')` $\rightarrow$ `StandardScaler()`
  * **Kategorikal:** `SimpleImputer(strategy='most_frequent')` $\rightarrow$ `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`

---

## 4. Feature Engineering: Validasi Matematis & Uji Kontribusi Eksperimental

### 4.1 Rumus Matematis 9 Fitur Rekayasa (*Row-Wise Deterministic*)
1. `Debt_to_Income_Ratio` $= \frac{\text{Outstanding\_Debt}}{\text{Annual\_Income}}$ ($r_{\text{train}} = -0.3180$)
2. `Loan_to_Income_Ratio` $= \frac{\text{Loan\_Amount\_Requested}}{\text{Annual\_Income}}$ ($r_{\text{train}} = +0.0013$)
3. `Expense_to_Income_Ratio` $= \frac{\text{Monthly\_Expenses} \times 12}{\text{Annual\_Income}}$ ($r_{\text{train}} = -0.3576$)
4. `Monthly_Disposable_Income` $= \frac{\text{Annual\_Income}}{12} - \text{Monthly\_Expenses}$ ($r_{\text{train}} = +0.4319$)
5. `Estimated_Monthly_Installment` (**Rumus Anuitas Standar Perbankan / EMI** dengan $r = \frac{\text{Interest\_Rate}}{100 \times 12}$ dan $n = \text{Loan\_Term}$):
   $$\text{EMI} = P \cdot \frac{r(1+r)^n}{(1+r)^n - 1} \quad (r_{\text{train}} = +0.2217)$$
6. `Installment_to_Income_Ratio` $= \frac{\text{EMI} \times 12}{\text{Annual\_Income}}$ ($r_{\text{train}} = -0.0010$)
7. `Is_Financial_Deficit` $= \mathbb{I}(\text{Monthly\_Expenses} \times 12 > \text{Annual\_Income})$ ($r_{\text{train}} = -0.2966$)
8. `Debt_Utilization_Ratio` $= \frac{\text{Outstanding\_Debt}}{\max(\text{Total\_Existing\_Loan\_Amount}, 1.0)}$ ($r_{\text{train}} = -0.0040$)
9. `Credit_Risk_Factor` $= \text{Default\_Risk} \times (1000 - \text{Credit\_Score})$ ($r_{\text{train}} = -0.3780$)

### 4.2 Uji Eksperimental Justifikasi Feature Engineering (5-Fold CV pada `X_train`)

| Konfigurasi Fitur | Model | Train ROC-AUC | Val ROC-AUC (Mean ± Std) | Val Accuracy | Val F1-Macro |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Original (25 fitur)** | Logistic Regression | 0.818 | 0.817 ± 0.005 | 0.850 | 0.829 |
| **Original (25 fitur)** | Random Forest (`max_depth=8`) | 0.902 | 0.820 ± 0.004 | 0.850 | 0.830 |
| **Original (25 fitur)** | HistGradientBoosting (`max_depth=6`) | 0.892 | 0.820 ± 0.005 | 0.850 | 0.829 |
| **Original + FE (34 fitur)** | Logistic Regression | 0.818 | 0.816 ± 0.004 | 0.850 | 0.830 |
| **Original + FE (34 fitur)** | Random Forest (`max_depth=8`) | 0.899 | **0.821 ± 0.003** | 0.850 | 0.830 |
| **Original + FE (34 fitur)** | HistGradientBoosting (`max_depth=6`) | 0.896 | 0.817 ± 0.006 | 0.850 | 0.829 |

* **Kesimpulan Berbasis Bukti:** Penambahan seluruh 9 fitur rekayasa sekaligus **tidak otomatis menaikkan performa pada semua model** (pada *Random Forest* naik tipis `+0.001` dengan standar deviasi lebih kecil, pada *Logistic Regression* praktis netral, dan pada *HistGradientBoosting* justru turun `-0.003` akibat kolinearitas/redundansi). Temuan ini mendasari perlunya **Feature Selection** pada Milestone 3 (Pertemuan 10).

---

## 5. Ringkasan Eksperimen Awal (Milestone 1 — Stratified 5-Fold CV)

Seluruh kandidat Milestone 1 dievaluasi ulang secara bersih pada `X_train` (41.600 sampel, 5-Fold CV & OOF):

| Model | Train ROC-AUC | Val ROC-AUC (Mean ± Std) | Gap ROC-AUC | Train Acc | Val Acc | Gap Acc | Val F1-Macro | OOF Prec (0) | OOF Rec (0) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy (Most Frequent)** | 0.500 | 0.500 ± 0.000 | 0.000 | 0.642 | 0.642 | 0.000 | 0.391 | 0.000 | 0.000 |
| **Logistic Regression** | 0.818 | 0.816 ± 0.004 | 0.002 | 0.850 | 0.850 | 0.000 | 0.830 | 0.850 | 0.705 |
| **Random Forest (depth=12)** | 0.972 | 0.817 ± 0.002 | **0.155** | 0.851 | 0.850 | 0.002 | 0.829 | 0.850 | 0.705 |
| **Decision Tree (depth=8)** | 0.840 | 0.812 ± 0.004 | 0.028 | 0.853 | 0.844 | 0.008 | 0.824 | 0.836 | 0.704 |
| **HistGradientBoosting (depth=6)** | 0.896 | 0.817 ± 0.006 | 0.079 | 0.850 | 0.850 | 0.000 | 0.829 | 0.850 | 0.705 |

* **Audit *Class Imbalance* (OOF `X_train`, Logistic Regression):** Penerapan `class_weight='balanced'` meningkatkan OOF Recall Kelas 0 dari `0.701` (TN = `10.450`, FP = `4.457`) menjadi `0.705` (TN = `10.512`, FP = `4.395` — menangkap **+62 kasus berisiko tambahan**) sekaligus menaikkan OOF F1-Macro dari `0.828` menjadi `0.830`.

---

## 6. Diagnosis Model Mendalam: Leakage, PFI, Overfitting, Error Analysis, & Fairness

### 6.1 Audit 4 Tipe Kebocoran Data (*Data Leakage*)
1. **Target Leakage (Lolos):** `Applicant_ID` dan label target dihapus dari matriks fitur $X$.
2. **Train-Test & Preprocessing Contamination (Lolos):** `X_test_LOCKED` tidak pernah disentuh pada tahap pengembangan; imputer, scaler, dan encoder hanya di-`fit` pada *training fold* di dalam `Pipeline`.
3. **Temporal Leakage (Tidak Relevan):** Dataset bersifat *cross-sectional snapshot*.
4. **Group / Duplicate Overlap Leakage (Lolos):** 0 baris duplikat penuh dan 52.000 `Applicant_ID` unik.

### 6.2 Gini Importance vs Permutation Feature Importance (Internal Validation Split `X_train`, $n=8.320$)
Evaluasi dijalankan pada *internal validation split* dari `X_train` (`scoring='roc_auc'`, 10 repetisi) tanpa menyentuh `X_test_LOCKED`:

| Peringkat | Fitur | Gini Importance (MDI) | Permutation Importance (AUC) | Permutation Std |
| :---: | :--- | :---: | :---: | :---: |
| **1** | `Credit_Score` | 0.259 | **0.029** | ± 0.004 |
| **2** | `Outstanding_Debt` | 0.009 | **0.002** | ± 0.001 |
| **3** | `Default_Risk` | 0.011 | **0.001** | ± 0.001 |
| **4** | `City/Town_Suburban` (`x6_Suburban`) | 0.001 | **0.001** | ± 0.000 |
| **5** | `Marital_Status_Divorced` (`x1_Divorced`) | 0.001 | **0.001** | ± 0.000 |

* **Catatan Kritis:** Nilai PFI mendekati nol pada fitur-fitur kolinear (seperti `Annual_Income`, `Loan_Amount_Requested`, dan rasio turunannya) tidak otomatis berarti fitur tersebut tidak informatif, melainkan informasinya tersubstitusi oleh fitur berkorelasi lain saat diacak secara tunggal.

### 6.3 Penjelasan Konsisten Overfitting (*Learning Curve* & *Validation Curve*)
* **Learning Curve (`Random Forest max_depth=12`, 100% *training fold*, $n=27.733$):**
  * **Accuracy:** Train `0.8518` vs Val `0.8497` (**Gap = `+0.0021`**).
  * **ROC-AUC:** Train `0.9743` vs Val `0.8187` (**Gap = `+0.1556`**).
* **Mengapa Terjadi Perbedaan Sinyal?** *Accuracy* hanya mengevaluasi keputusan biner di threshold `0.50`, sedangkan *ROC-AUC* mengevaluasi peringkat (*ranking*) probabilitas di seluruh threshold. Pohon sedalam `max_depth=12` menghafal *noise* probabilitas pada data latih sehingga **terbukti mengalami *overfitting* (*high variance*) pada estimasi probabilitas**.
* **Validation Curve (`max_depth` pada 3-Fold CV `X_train`):**
  * `depth=4`: Train `0.833`, Val `0.820`, Gap `0.014`
  * `depth=6`: Train `0.861`, Val `0.820`, Gap `0.041`
  * **`depth=8`: Train `0.905`, Val `0.821` (Puncak), Gap `0.085`**
  * `depth=12`: Train `0.974`, Val `0.819`, Gap `0.155`
  * `depth=20`: Train `0.993`, Val `0.818`, Gap `0.175`

### 6.4 Error Analysis (*Mutually Exclusive*) & Audit Awal Disparitas Subgrup (OOF `X_train`, $n=41.600$)
Dari **41.600 sampel OOF `X_train`**, `Random Forest (depth=12)` menghasilkan **6.253 galat (15.03%)**: **4.397 False Positives** (risiko kredit macet) dan **1.856 False Negatives** (*opportunity loss*).

| Kategori Akar Masalah (*Mutually Exclusive*) | Jumlah Kasus | Proporsi (%) |
| :--- | :---: | :---: |
| 1. Kasus Ambang Batas Ragu-Ragu ($0.42 \le p \le 0.58$) | 2 | 0.03% |
| 2. Anomali Kontradiksi Data Sintetis (`Unemployed` + Profesi Formal) | 962 | 15.38% |
| 3. Rentang Nilai Ekstrem (`Age > 66` atau Plafon `> 39.100`) | 163 | 2.61% |
| 4. Residu / Keterbatasan Interaksi Fitur & *Irreducible Noise* | 5.126 | 81.98% |
| **Total** | **6.253** | **100.00%** |

* **Audit Awal Disparitas Subgrup (Menghindari *Overclaim* Bebas Bias):**
  * **Gender:** `Female` ($n=20.792$) mencatat OOF ROC-AUC `0.810` & Recall Kelas 0 `0.699`, sedangkan `Male` ($n=20.808$) mencatat OOF ROC-AUC `0.824` & Recall Kelas 0 `0.711`.
  * **Marital Status:** `Divorced` ($n=4.209$) mencatat OOF ROC-AUC `0.807` & Recall Kelas 0 `0.682`, lebih rendah dari `Married` (AUC `0.819`, Recall `0.710`) dan `Single` (AUC `0.818`, Recall `0.705`).
  * **Kesimpulan:** Meskipun PFI atribut demografis sangat kecil, **terbukti terdapat disparitas performa terukur antar subgrup**, sehingga model tidak boleh diklaim bebas dari bias.

### 6.5 Model Card Standar & Kesimpulan Akhir Milestone 1 (Sebelum Milestone 2)
* **Experiment Tracking Log M1 (EXP-001 s.d. EXP-005):** Terdokumentasi lengkap pada Bagian 8.5 [machinelearning.ipynb](machinelearning.ipynb) murni berbasis 5-Fold CV & OOF `X_train` (`X_test_LOCKED` tetap dikunci).
* **Model Card Standar M1 (Direvisi Sesuai 5 Kritik UTS):**
  * *Intended Use:* Sistem pendukung keputusan awal (*Credit Underwriting Decision Support*) dengan supervisi manusia (*Human-in-the-Loop*); tidak diperkenankan untuk keputusan 100% otomatis.
  * *Kinerja & Peringatan Overfitting:* Kandidat M1 (`LR`, `RF d=12`, `HGB d=6`) mencapai Val ROC-AUC `0.816–0.817` dan OOF Recall Kelas 0 `0.705`, namun `RF d=12` terbukti mengalami *overfitting* probabilitas (`Gap ROC-AUC = 0.155` vs `Gap Accuracy = 0.002`) dan polarisasi probabilitas ekstrem (`0.03%` galat di zona ragu-ragu).
  * *Catatan Etis & Integritas Data:* Dataset mengandung anomali sintetis masif (`15.38%` galat OOF berasal dari `Unemployed` + profesi formal) dan disparitas performa nyata antar subgrup `Gender` dan `Marital_Status` (model **tidak diklaim bebas bias**).
* **Kesimpulan Akhir Milestone 1:** (1) Fitur finansial dominan adalah `Credit_Score`, `Loan_Amount_Requested`, dan `Annual_Income`; (2) 9 fitur rekayasa (termasuk rumus anuitas EMI) tidak otomatis menaikkan semua model secara seragam pada 5-Fold CV; (3) diperlukan regularisasi struktural & eksplorasi paradigma model tambahan pada **Milestone 2**, diikuti *Feature Selection* di **Milestone 3** serta kalibrasi probabilitas di **Milestone 4**.

---

## 7. Laporan Milestone 2 (Pertemuan 9): Pengembangan Model & Eksperimen Komparatif

### 7.1 Review Initial Experiments (Tinjauan Milestone 1)
* **Kelemahan Milestone 1:** (1) `Random Forest (max_depth=12)` mengalami *overfitting* probabilitas berat (`Gap ROC-AUC = 0.155`); (2) `Logistic Regression` sangat stabil tetapi terbatas pada batas keputusan linear; (3) `Decision Tree` tunggal memiliki variansi tinggi dan Precision Kelas 0 terendah (`0.836`); (4) belum ada eksplorasi algoritma *boosting* dengan regularisasi eksplisit L2 maupun arsitektur non-pohon (*neural network*).
* **Aspek Pengembangan:** Menerapkan regularisasi struktural pada *Random Forest* serta mengembangkan tiga kandidat model tambahan dari paradigma berbeda, lalu membandingkan seluruhnya secara konsisten pada **Stratified 5-Fold CV (`X_train`)** tanpa menyentuh `X_test_LOCKED`.

### 7.2 Additional Model Development (Kandidat Tambahan Milestone 2)
1. **Random Forest Regularized (`max_depth=8, min_samples_leaf=10, class_weight='balanced'`):** Menguji langsung efek pembatasan kedalaman dan ukuran daun terhadap penurunan *overfitting* ROC-AUC.
2. **Extra Trees Classifier (`n_estimators=150, max_depth=10, min_samples_leaf=5, class_weight='balanced'`):** *Extremely Randomized Bagging* untuk menekan variansi probabilitas pada data sintetis yang mengandung *noise*.
3. **XGBoost Classifier (`n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, min_child_weight=10, scale_pos_weight=n_neg/n_pos`):** *Regularized Gradient Boosting* standar industri untuk data tabular finansial dengan penalti L2 dan subsampling eksplisit.
4. **MLP Neural Network (`hidden_layer_sizes=(64, 32), activation='relu', alpha=0.01, batch_size=256, max_iter=50, early_stopping=True`):** Paradigma non-pohon dengan batas keputusan halus dan *early stopping* internal.

### 7.3 Comparative Experimentation (Stratified 5-Fold CV pada `X_train`, `X_test_LOCKED` Independen)

| Model | Tahap | Train ROC-AUC | Val ROC-AUC (Mean ± Std) | Gap ROC-AUC | Train Acc | Val Acc | Gap Acc | Val F1-Macro | Val PR-AUC | OOF Prec (0) | OOF Rec (0) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy (Most Frequent)** | Base | 0.500 | 0.500 ± 0.000 | 0.000 | 0.642 | 0.642 | 0.000 | 0.391 | 0.642 | 0.000 | 0.000 |
| **Logistic Regression** | M1 | 0.818 | 0.816 ± 0.004 | **0.002** | 0.850 | 0.850 | 0.000 | **0.830** | 0.842 | 0.850 | 0.705 |
| **Decision Tree (d=8)** | M1 | 0.840 | 0.812 ± 0.004 | 0.028 | 0.853 | 0.844 | 0.008 | 0.824 | 0.832 | 0.836 | 0.704 |
| **Random Forest (d=12)** | M1 | 0.972 | 0.817 ± 0.002 | 0.155 | 0.851 | 0.850 | 0.002 | 0.829 | 0.840 | 0.850 | 0.705 |
| **HistGradientBoosting (d=6)** | M1 | 0.896 | 0.817 ± 0.006 | 0.079 | 0.850 | 0.850 | 0.000 | 0.829 | 0.841 | 0.850 | 0.705 |
| **Random Forest (d=8, reg)** | **M2** | 0.891 | **0.820 ± 0.003** | 0.071 | 0.850 | 0.850 | 0.000 | **0.830** | 0.844 | 0.850 | 0.705 |
| **Extra Trees (d=10, reg)** | **M2** | 0.892 | **0.820 ± 0.004** | 0.071 | 0.850 | 0.850 | 0.001 | 0.829 | **0.846** | 0.850 | 0.705 |
| **XGBoost (d=4, reg)** | **M2** | 0.882 | 0.817 ± 0.004 | 0.065 | 0.850 | 0.850 | 0.000 | **0.830** | 0.840 | 0.850 | 0.705 |
| **MLP Neural Network** | **M2** | 0.845 | 0.816 ± 0.003 | **0.028** | 0.849 | 0.849 | 0.001 | 0.828 | 0.839 | 0.850 | 0.702 |

### 7.4 Result Analysis (Analisis Hasil Milestone 2)
1. **Model Terbaik Berdasarkan Metrik:** **Extra Trees (`max_depth=10, min_samples_leaf=5`)** dan **Random Forest Regularized (`max_depth=8, min_samples_leaf=10`)** mencatat performa generalisasi terbaik dengan **Val ROC-AUC = `0.820`** (Extra Trees unggul di **Val PR-AUC = `0.846`**, sementara RF Regularized memiliki standar deviasi antar-fold lebih rapat `±0.003` dan **Val F1-Macro = `0.830`**).
2. **Keberhasilan Reduksi Overfitting:** Regularisasi kedalaman dan ukuran daun memangkas `Gap ROC-AUC` lebih dari separuhnya (dari **`0.155`** pada RF `d=12` menjadi **`0.071`** pada RF `d=8, reg` dan Extra Trees), sekaligus menaikkan Val ROC-AUC (`0.817` $\rightarrow$ `0.820`).
3. **Perbandingan Paradigma:** *Randomized Bagging* (`Extra Trees` & `RF Reg`) lebih tahan terhadap *label noise* data sintetis dibanding *Gradient Boosting* (`XGBoost d=4`: Val AUC `0.817`, Gap `0.065`; `HGB d=6`: Val AUC `0.817`, Gap `0.079`). *MLP Neural Network* menunjukkan ketahanan *overfitting* terbaik di antara model non-linear (`Gap ROC-AUC = 0.028`) meski sedikit tertinggal pada OOF Recall Kelas 0 (`0.702`).
4. **Keterbatasan Eksperimen:** Konvergensi seluruh paradigma model di rentang Val ROC-AUC `0.816–0.820` mengindikasikan adanya *irreducible noise* dari artefak data sintetis; selain itu, 34 fitur (53 pasca-encoding) masih digunakan seluruhnya tanpa seleksi fitur sistematis dan ambang batas keputusan masih default (`0.50`).

### 7.5 Next-Stage Plan (Rencana Pertemuan 10–14)
1. **Milestone 3 (Pertemuan 10 — Feature Analysis, Engineering, & Feature Selection):** Membandingkan **Experiment A (Original)**, **Experiment B (Engineered)**, **Experiment C (Selected)**, dan **Experiment D (Engineered + Selected)** dengan seleksi fitur di dalam *training fold* CV.
2. **Milestone 4 (Pertemuan 11 — Advanced Modeling & Representation):** Eksplorasi transformasi fitur robust (`QuantileTransformer` / `PowerTransformer`) serta kalibrasi probabilitas / *Stacking Ensemble*.
3. **Pertemuan 12–14 (Tuning, Cost-Sensitive Thresholding, & Final Blind Evaluation):** Optimasi hiperparameter dan ambang batas keputusan berbasis biaya bisnis pada CV, lalu membuka **`X_test_LOCKED` (10.400 sampel) tepat satu kali** sebagai evaluasi independen final beserta interpretasi SHAP.

---

## 8. Laporan Milestone 3 (Pertemuan 10): Feature Analysis, Feature Engineering, & Feature Selection

### 8.1 Review Previous Experiments (Tinjauan Milestone 2)
* **Kandidat Model untuk Eksperimen P10:** `Extra Trees (d=10, reg)` (Val ROC-AUC `0.820`, PR-AUC `0.846`), `Random Forest (d=8, reg)` (Val ROC-AUC `0.820 ± 0.003`), `XGBoost (d=4, reg)` (Val ROC-AUC `0.817`, Gap `0.065`), serta `Logistic Regression` (Val ROC-AUC `0.816`, Gap `0.002`).
* **Permasalahan Fitur:** Dimensi besar pasca-encoding (53 kolom), multikolinearitas kuat antar fitur finansial, dan bukti awal bahwa fitur rekayasa mentah tidak selalu menaikkan kinerja *boosting*.

### 8.2 Feature Analysis (Murni pada `X_train` — `X_test_LOCKED` Tetap Dikunci)
* **Konsentrasi Sinyal Statistik & Non-Linear (dari 44 kolom pasca-OHE fitur asli):**
  | Peringkat | Fitur | ANOVA F-Score | p-value | Mutual Information ($n=8.000$) | Korelasi Pearson ($r$) |
  | :---: | :--- | :---: | :---: | :---: | :---: |
  | **1** | `Credit_Score` | 25.477,383 | 0.000 | 0.233 | +0.616 |
  | **2** | `Loan_Amount_Requested` | 14.508,080 | 0.000 | 0.194 | +0.508 |
  | **3** | `Annual_Income` | 11.966,130 | 0.000 | 0.160 | +0.473 |
  | **4** | `Age` | 1.490,275 | 0.000 | 0.093 | -0.186 |
  | **5–44** | 40 kolom lainnya (11 numerik + 29 OHE kategorikal) | < 4,000 | > 0.047 | $\le 0.004$ | $|r| \le 0.006$ |
* **Multikolinearitas Tinggi ($|r| > 0.50$ pada `X_train`):** `Annual_Income` $\leftrightarrow$ `Loan_Amount_Requested` ($|r| = 0.850$), `Credit_Score` $\leftrightarrow$ `Loan_Amount_Requested` ($|r| = 0.704$), dan `Annual_Income` $\leftrightarrow$ `Credit_Score` ($|r| = 0.652$).

### 8.3 Feature Engineering & Feature Selection Strategy
* **Dokumentasi Sebelum vs Sesudah Feature Engineering:**
  * **Sebelum (*Original*):** 25 fitur asli (15 numerik + 10 kategorikal) $\rightarrow$ **44 kolom** pasca-OHE.
  * **Sesudah (*Engineered M3*):** 36 fitur (26 numerik + 10 kategorikal) $\rightarrow$ **55 kolom** pasca-OHE, yakni 9 fitur rasio finansial Bagian 4 ditambah 2 fitur berbasis *Error Analysis* (seluruhnya *row-wise deterministic*):
    1. `Total_Monthly_Obligation_Ratio` $= \frac{\text{Monthly\_Expenses} + \text{EMI}}{\text{Annual\_Income} / 12}$ (total beban pengeluaran + cicilan anuitas bulanan).
    2. `Is_Employment_Anomaly` $= \mathbb{I}(\text{Unemployed} \land \text{Occupation\_Type} \in \{\text{Salaried, Professional, Business}\})$.
* **Metode Feature Selection (*Leakage-Free* di dalam `Pipeline` CV):**
  * Menggunakan **Model-Based Selection (`SelectFromModel`)** dengan `ExtraTreesClassifier(n_estimators=50, max_depth=8, class_weight='balanced')` dan `threshold='mean'` yang di-`fit` ulang pada setiap *training fold* CV.
  * **Hasil Reduksi Dimensi:**
    * **Exp C (Selected dari Original):** **4/44 fitur dipertahankan (reduksi 90.9%)** $\rightarrow$ `['Age', 'Annual_Income', 'Credit_Score', 'Loan_Amount_Requested']`.
    * **Exp D (Selected dari Engineered):** **10/55 fitur dipertahankan (reduksi 81.8%)** $\rightarrow$ 4 fitur inti + 6 fitur rekayasa (`Debt_to_Income_Ratio`, `Loan_to_Income_Ratio`, `Expense_to_Income_Ratio`, `Monthly_Disposable_Income`, `Is_Financial_Deficit`, `Credit_Risk_Factor`).

### 8.4 Comparative Feature Experimentation (Exp A, B, C, D — Stratified 5-Fold CV pada `X_train`)

| Model | Eksperimen | Jml Fitur | Train AUC | Val AUC (Mean ± Std) | Gap AUC | Val Acc | Val F1-Macro | Val PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Extra Trees (d=10, reg)** | Exp A: Original | 44 | 0.904 | 0.820 ± 0.004 | 0.084 | 0.850 | 0.830 | **0.847** |
| **Extra Trees (d=10, reg)** | **Exp B: Engineered** | 55 | 0.886 | **0.821 ± 0.004** | **0.065** | 0.850 | 0.829 | 0.846 |
| **Extra Trees (d=10, reg)** | Exp C: Selected (Orig+SFM) | 4 | 0.909 | 0.819 ± 0.004 | 0.091 | 0.850 | 0.830 | 0.842 |
| **Extra Trees (d=10, reg)** | Exp D: Eng + Selected (SFM) | 10 | 0.890 | 0.817 ± 0.003 | 0.073 | 0.850 | 0.830 | 0.839 |
| **Random Forest (d=8, reg)** | Exp A: Original | 44 | 0.897 | 0.819 ± 0.003 | 0.078 | 0.850 | 0.830 | 0.842 |
| **Random Forest (d=8, reg)** | Exp B: Engineered | 55 | 0.890 | **0.820 ± 0.003** | 0.070 | 0.850 | 0.830 | 0.844 |
| **Random Forest (d=8, reg)** | Exp C: Selected (Orig+SFM) | 4 | 0.885 | 0.819 ± 0.004 | **0.066** | 0.850 | 0.830 | 0.843 |
| **Random Forest (d=8, reg)** | Exp D: Eng + Selected (SFM) | 10 | 0.893 | 0.817 ± 0.003 | 0.077 | 0.850 | 0.830 | 0.840 |
| **XGBoost (d=4, reg)** | Exp A: Original | 44 | 0.880 | 0.818 ± 0.005 | 0.063 | 0.850 | 0.830 | 0.840 |
| **XGBoost (d=4, reg)** | Exp B: Engineered | 55 | 0.883 | 0.817 ± 0.003 | 0.066 | 0.850 | 0.830 | 0.839 |
| **XGBoost (d=4, reg)** | **Exp C: Selected (Orig+SFM)** | **4** | 0.856 | **0.820 ± 0.004** | **0.036** | 0.850 | **0.830** | **0.843** |
| **XGBoost (d=4, reg)** | Exp D: Eng + Selected (SFM) | 10 | 0.866 | 0.816 ± 0.005 | 0.050 | 0.850 | 0.830 | 0.838 |
| **Logistic Regression** | Exp A: Original | 44 | 0.818 | 0.817 ± 0.005 | 0.002 | 0.850 | 0.829 | 0.842 |
| **Logistic Regression** | Exp B: Engineered | 55 | 0.818 | 0.816 ± 0.004 | 0.002 | 0.850 | 0.830 | 0.842 |
| **Logistic Regression** | **Exp C: Selected (Orig+SFM)** | **4** | 0.817 | **0.817 ± 0.004** | **0.000** | 0.850 | **0.830** | 0.842 |
| **Logistic Regression** | Exp D: Eng + Selected (SFM) | 10 | 0.817 | 0.817 ± 0.005 | 0.000 | 0.850 | 0.830 | 0.842 |

### 8.5 Results Analysis & Model Improvement Decision
1. **Apakah Feature Engineering meningkatkan performa?** Tidak secara seragam; `Exp B` hanya sedikit membantu `Extra Trees` (`0.820 -> 0.821`) dan `Random Forest` (`0.819 -> 0.820`), tetapi sedikit menurunkan `XGBoost` (`0.818 -> 0.817`) akibat kolinearitas.
2. **Apakah Feature Selection bermanfaat?** **Ya, sangat nyata pada `XGBoost` dan `Logistic Regression`:** pada `XGBoost`, `Exp C` (4 fitur) menaikkan Val ROC-AUC (`0.818 -> 0.820`) dan Val PR-AUC (`0.840 -> 0.843`) sekaligus **memangkas `Gap ROC-AUC` dari `0.063` menjadi `0.036`**.
3. **Pengurangan Fitur & Penyederhanaan Model:** Dimensi menyusut **90.9%** (`44 -> 4` fitur) pada `Exp C`, menghilangkan kebutuhan encoding 29 kolom kategorikal non-informatif.
4. **Keputusan Konfigurasi untuk Milestone 4:**
   * **Konfigurasi Utama (`Exp C` — 4 Fitur Inti Terpilih):** Digunakan untuk `XGBoost`, `Random Forest`, `Logistic Regression`, dan eksplorasi representasi lanjutan di Milestone 4 (*Quantile/Spline/Polynomial + Calibration*).
   * **Konfigurasi Pembanding Khusus (`Exp B` — Engineered):** Dipertahankan khusus untuk `Extra Trees` (`Val ROC-AUC = 0.821`, `Gap = 0.065`).

---

## 9. Laporan Milestone 4 (Pertemuan 11): Pengembangan Model & Representasi Data Lanjutan

### 9.1 Diagnose Current Model (Tinjauan Kritis Milestone 2 & 3)
* **Model Terbaik Sebelumnya:** `Extra Trees (d=10, reg)` pada `Exp B` (55 kolom Engineered: Val ROC-AUC `0.821`, Gap `0.065`) dan `XGBoost (d=4, reg)` pada `Exp C` (4 Fitur Inti: Val ROC-AUC `0.820`, Gap `0.036`).
* **Kelemahan yang Diidentifikasi:** (1) Distribusi probabilitas model pohon bersifat *overconfident* (tidak terkalibrasi baik, Brier Score `0.135–0.143` dan Log-Loss `0.447–0.465`), yang berisiko mengganggu *Cost-Sensitive Threshold Tuning* pada tahap P12; (2) `StandardScaler` sensitif terhadap outlier ekstrem dan `Logistic Regression` linear belum memanfaatkan representasi kurva non-linear; (3) belum ada eksplorasi kalibrasi probabilitas maupun *Stacking Ensemble* lintas paradigma.

### 9.2 Experimental Design & Comparative Results (5-Fold CV & OOF pada `X_train`, `X_test_LOCKED` Tetap Dikunci)

| Eksperimen | Representasi & Arsitektur | Train AUC | Val AUC (Mean ± Std) | Gap AUC | Val PR-AUC | Val F1-Macro | OOF Brier Score | OOF Log-Loss | OOF Rec (0) | Waktu (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp A1 (Prev Best 1)** | `StandardScaler` + `XGBoost (d=4, reg)` (4 Fitur) | 0.856 | 0.820 ± 0.004 | 0.036 | 0.843 | 0.830 | 0.135 | 0.447 | 0.705 | **5.07** |
| **Exp A2 (Prev Best 2)** | `StandardScaler` + OHE + `Extra Trees` (55 Kolom) | 0.886 | **0.821 ± 0.004** | 0.065 | **0.846** | 0.829 | 0.143 | 0.465 | 0.705 | 18.61 |
| **Exp B (Improved Rep)** | `Quantile` + `B-Spline` + `Interactions` + `LogReg` (4 Fitur) | 0.827 | 0.818 ± 0.003 | **0.009** | 0.840 | 0.825 | 0.139 | 0.465 | **0.706** | 41.71 |
| **Exp C (Calibrated)** | `Quantile` + `Isotonic-Calibrated XGBoost` (4 Fitur) | 0.853 | **0.820 ± 0.005** | **0.034** | 0.843 | **0.830** | **0.128** | **0.423** | 0.705 | 16.78 |
| **Exp D (Stacking)** | `Stacking (XGB + ET + Spline-LR -> LR)` (4 Fitur) | 0.885 | 0.819 ± 0.005 | 0.066 | 0.841 | 0.830 | **0.128** | **0.423** | 0.705 | 84.24 |

### 9.3 Analisis Hasil, Keterbatasan, & Rekomendasi Model untuk Tahap P12
1. **Peningkatan Substansial pada Kalibrasi Probabilitas (`Exp C`):** Meskipun Val ROC-AUC tetap berada di batas *plateau* dataset (`0.818–0.821`), **`Exp C (Quantile + Isotonic-Calibrated XGBoost)`** memangkas **OOF Brier Score dari `0.135–0.143` menjadi `0.128`** dan **OOF Log-Loss dari `0.447–0.465` menjadi `0.423`**, sekaligus menurunkan `Gap ROC-AUC` menjadi `0.034` dengan waktu komputasi efisien (`16.78s`, lebih cepat dari `Exp A2` `18.61s` dan `Exp B` `41.71s`).
2. **Efektivitas Representasi Non-Linear (`Exp B`):** Representasi *Quantile + B-Spline + Pairwise Interaction* menaikkan performa `Logistic Regression` (`0.817 -> 0.818`) dengan `Gap ROC-AUC` terendah di antara model non-linear (`0.009`) dan `OOF Recall Kelas 0` tertinggi (`0.706`).
3. **Evaluasi Kritis *Stacking Ensemble* (`Exp D`):** *Stacking* menambah kompleksitas dan waktu komputasi **~5× lebih lama dari `Exp C` (`84.24s`)** serta memperlebar `Gap ROC-AUC` (`0.066`), namun tidak mengungguli `Exp C` pada metrik mana pun — sehingga ditolak berdasarkan prinsip *parsimony* (kesederhanaan model).
4. **Rekomendasi untuk Tahap P12:** Menjadikan **`Exp C (Quantile + Isotonic-Calibrated XGBoost, 4 Fitur Inti)`** sebagai **kandidat utama** untuk *Hyperparameter Tuning*, *Cost-Sensitive Threshold Tuning* (memanfaatkan probabilitas yang kini terkalibrasi akurat), dan evaluasi independen tunggal pada **`X_test_LOCKED`** di tahap akhir, dengan **`Exp B (Spline-LR)`** sebagai pembanding *low-variance*.

---

## 10. Laporan Milestone 5: Evaluasi Diagnostik Mendalam

Seluruh 6 eksperimen diagnostik dijalankan murni pada prediksi **OOF / CV `X_train` (`n = 41.600`)** menggunakan kandidat utama M4 (`Exp C: Quantile + Isotonic-Calibrated XGBoost`, Top-4), dengan **`X_test_LOCKED` tetap dikunci**:
1. **Error Distribution & Segment-Based Analysis (M5-1 & M5-2):** Profil rata-rata fitur inti antara **FP** (`Credit_Score = 775.72`, `Prob = 0.850`) sangat mirip dengan **TP** (`774.55`, `0.850`), dan **FN** (`448.79`, `0.150`) sangat mirip dengan **TN** (`450.03`, `0.150`). Pada segmentasi `Credit_Score`, segmen `<670` memiliki `Actual_Pos_Rate ≈ 15.0%` dan segmen `≥670` memiliki `Actual_Pos_Rate ≈ 85.0%`, dengan `ROC-AUC` intra-segmen `0.500–0.513` (mendekati acak). Pola ini mengindikasikan kuat bahwa dataset sintetis memiliki batas keputusan tajam di sekitar `Credit_Score ≈ 670` dengan **~15% *irreducible symmetric label noise*** (estimasi empiris *Bayes Accuracy* `≈ 85.0%`, *Brier* `≈ 0.1275`, *Log-Loss* `≈ 0.4227`).
2. **Threshold Sensitivity (M5-3):** Karena probabilitas posterior terklaster di `0.15` dan `0.85`, rentang threshold `0.30–0.70` menghasilkan FP/FN nyaris identik (`4.395–4.399` FP, `1.856–1.858` FN), dengan *Expected Cost* (`5×FP + FN`) minimum pada `threshold = 0.50` (`23.831`).
3. **Diagnostic Curves & Learning Curve (M5-4 & M5-5):** `Gap ROC-AUC` menyusut stabil dari `0.076` (`n=2.773`) menjadi `0.038` (`n=27.733`), dan `Val ROC-AUC` mendatar di `0.817–0.820`.
4. **Robustness & Stability (M5-6):** Stabil lintas 5 *random seeds* (`ROC-AUC = 0.8237 ± 0.0010`, `Brier = 0.1261 ± 0.0000`) dan tahan terhadap *Gaussian noise* hingga `10%` standar deviasi fitur (`AUC = 0.823 -> 0.827`).

---

## 11. Laporan Milestone 6: Hyperparameter Tuning & Final Model Selection

Dilakukan tuning pada 3 keluarga algoritma berbeda (`RandomizedSearchCV` / `GridSearchCV`, 5-Fold CV pada `X_train`, `scoring='neg_log_loss'`):

| Model | Best Hyperparameters Utama | Val AUC (Mean ± Std) | Gap AUC | Val F1-Macro | OOF Brier | OOF Log-Loss | OOF Rec (0) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline: Logistic Regression (Top-4)** | `class_weight='balanced'` | 0.817 ± 0.004 | **0.000** | 0.830 | 0.143 | 0.469 | 0.705 |
| **Tuned XGBoost (Top-4)** | `d=3, n=100, lr=0.05, mcw=20, sub=0.7, l2=3, l1=1` | 0.819 ± 0.004 | 0.021 | 0.830 | 0.128 | 0.424 | 0.705 |
| **Tuned XGBoost + Isotonic Cal (Top-4)** | *Tuned XGBoost + Isotonic Calibration (`cv=3`)* | **0.820 ± 0.005** | **0.019** | **0.830** | **0.128** | **0.423** | **0.705** |
| **Tuned Extra Trees (Top-4)** | `n=250, d=6, leaf=40, split=20, mf=0.75` | 0.818 ± 0.004 | 0.023 | 0.830 | 0.128 | 0.424 | 0.705 |
| **Tuned Spline + LogReg (Top-4)** | `n_knots=8, C=2.0` | 0.819 ± 0.004 | 0.001 | 0.825 | 0.136 | 0.447 | 0.693 |

* **Model Final Terpilih:** **`Tuned XGBoost + Isotonic Calibration (Top-4 Fitur Inti)`** — kombinasi terbaik antara `Val ROC-AUC` (`0.820`), kalibrasi probabilitas yang mendekati estimasi batas empiris *noise* dataset (`OOF Brier = 0.128`, `OOF Log-Loss = 0.423`), *overfitting* sangat rendah (`Gap = 0.019`, turun **87.7%** dari `RF d=12` M1), serta input ringkas 4 fitur.

---

## 12. Laporan Milestone 7: Final Blind Hold-Out Evaluation, Explainability, & Reproducibility

### 12.1 Final Blind Hold-Out Evaluation (`X_test_LOCKED` Dibuka Tepat 1×, `n = 10.400`)

| Evaluasi | ROC-AUC | PR-AUC | Accuracy | F1-Macro | Brier Score | Log-Loss | Prec (0) | Rec (0) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold CV Validation (`X_train`, `n=41.600`)** | 0.820 | 0.840 | 0.850 | 0.830 | 0.128 | 0.423 | 0.850 | 0.705 |
| **BLIND HOLD-OUT TEST (`X_test_LOCKED`, `n=10.400`)** | **0.822** | **0.847** | **0.8511** | **0.8311** | **0.127** | **0.421** | **0.8513** | **0.7081** |

### 12.2 Explainability, Fairness Final, & Robustness Final (`X_test_LOCKED`)
* **Explainability (Global PFI, PDP/ICE, & Local Cases):** `Credit_Score` menjadi kontributor dominan pada PFI (`0.188 ± 0.006`), dan kurva PDP/ICE memperlihatkan lompatan probabilitas tajam di `Credit_Score ≈ 670` (dari `~0.15` ke `~0.85`).
* **Final Subgroup Fairness Audit (`X_test_LOCKED`):** `Female` (`AUC = 0.827`, `Rec_0 = 0.703`) vs `Male` (`AUC = 0.817`, `Rec_0 = 0.713`); `Divorced` (`AUC = 0.823`, `Rec_0 = 0.711`), `Married` (`0.818`, `0.701`), `Single` (`0.828`, `0.715`). Pemantauan *proxy bias* dan supervisi manusia (*Human-in-the-Loop*) tetap wajib diterapkan.
* **Final Robustness (`X_test_LOCKED`):** Tahan terhadap *Gaussian noise* `5%–10%` (`AUC = 0.820–0.823`), menurun moderat pada noise `20%` (`AUC = 0.816`, `Acc = 0.808`).

### 12.3 Reproducibility & Cara Menjalankan Ulang
* **Lingkungan Terverifikasi:** `Python 3.12.3`, `numpy 2.1.3`, `pandas 2.2.3`, `scikit-learn 1.5.2`, `xgboost 2.1.3`, `joblib 1.4.2`, `RANDOM_STATE = 42`.
* **Artefak Model Final:** `final_loan_approval_model.joblib` (terverifikasi *reload* dengan prediksi identik `np.allclose == True`).
* **Instruksi Reproduksi:**
  ```bash
  pip install -r requirements.txt
  jupyter nbconvert --to notebook --execute --inplace machinelearning.ipynb
  ```
