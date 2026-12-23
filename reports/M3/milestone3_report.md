# Laporan Milestone 3 (Pertemuan 10): Feature Analysis, Feature Engineering, & Feature Selection

**Project ID:** A10  
**Judul Proyek:** Prediksi Persetujuan Pinjaman (*Loan Approval*) Berbasis Classical Machine Learning dan Rekayasa Rasio Risiko Finansial  
**Kelas / Kelompok:** IF-A Pagi / Ajarin Dong Puh  
**Anggota:** Alvin Dinata (231111420), James (231111512), Vera Nataria (231110030)  
**Notebook Terkait:** [`../../notebooks/06_advanced_experiments.ipynb`](../../notebooks/06_advanced_experiments.ipynb) | **Data Log:** [`../../experiments/feature_experiments/m3_feature_experiments.csv`](../../experiments/feature_experiments/m3_feature_experiments.csv)

---

## 1. Project Overview and Previous Findings

Proyek A10 bertujuan membangun model klasifikasi biner yang andal dan tervalidasi untuk memprediksi status persetujuan pinjaman (`Loan_Approval_Status`: `1 = Disetujui`, `0 = Ditolak`) pada `Loan Dataset.csv` [6]. Dalam domain *credit underwriting* perbankan, kesalahan prediksi bersifat asimetris: *False Positive* (FP) menimbulkan risiko kredit macet (*Non-Performing Loan*), sedangkan *False Negative* (FN) menimbulkan *opportunity loss*.

### Temuan Utama Sebelumnya (Milestone 1 & Milestone 2)
- **Ketimpangan Kelas & *Accuracy Paradox*:** Proporsi target adalah 64,17% Disetujui vs 35,83% Ditolak (rasio 1,79:1). Model naif `DummyClassifier` memperoleh akurasi 64,2% namun gagal mendeteksi 100% nasabah berisiko (`Recall Kelas 0 = 0,000`).
- **Indikasi Data Sintetis:** Dataset memiliki 0 *missing values* dan 0 duplikat penuh pada 52.000 baris, tetapi mengandung anomali logika bisnis masif (100% `Existing_Loans == 0` memiliki utang aktif; 100% `Unemployed` memiliki profesi formal).
- **Perbaikan Overfitting M2:** Regularisasi pada `Random Forest (d=8, leaf=10)` dan `Extra Trees (d=10, leaf=5)` memangkas `Gap ROC-AUC` lebih dari separuhnya (dari `0,155` pada `RF d=12` menjadi `0,071`) sekaligus menaikkan `Val ROC-AUC` menjadi `0,820`.

---

## 2. Review of Previous Model Experiments

Berdasarkan evaluasi konsisten **Stratified 5-Fold Cross-Validation pada `X_train` (41.600 sampel)** di Milestone 2 (`X_test_LOCKED` 10.400 sampel tetap dikunci):

- **Model Kandidat yang Dipilih untuk Eksperimen P10 (4 Keluarga Berbeda):**
  1. `Extra Trees (d=10, reg)` [4] — Val ROC-AUC `0,820 ± 0,004`, Val PR-AUC `0,846`, Gap `0,071`.
  2. `Random Forest (d=8, reg)` [3] — Val ROC-AUC `0,820 ± 0,003`, Val F1-Macro `0,830`, Gap `0,071`.
  3. `XGBoost (d=4, reg)` [2] — Val ROC-AUC `0,817 ± 0,004`, Gap `0,065`, Val F1-Macro `0,830`.
  4. `Logistic Regression` [1] — Val ROC-AUC `0,816 ± 0,004`, Gap `0,002` (pembanding linear paling stabil).
- **Kelemahan & Permasalahan Fitur yang Diidentifikasi:**
  - Seluruh 34 fitur (53 kolom pasca-*one-hot encoding*) dipakai bersama tanpa seleksi fitur.
  - Uji awal di Bagian 5 menunjukkan penambahan 9 fitur rekayasa sekaligus tidak selalu menaikkan performa (sedikit menurunkan model *boosting* akibat redundansi/kolinearitas).
  - Diperlukan analisis fitur mendalam dan perbandingan sistematis antara fitur asli, fitur rekayasa, dan fitur terseleksi.

---

## 3. Dataset and Feature Characteristics

- **Sumber Data:** `data/raw/Loan Dataset.csv` [6] (52.000 baris × 27 kolom).
- **Komposisi Fitur Asli (25 Fitur Prediktor setelah menghapus `Applicant_ID` dan target):**
  - **15 Fitur Numerik:** `Age`, `Dependents`, `Annual_Income`, `Monthly_Expenses`, `Credit_Score`, `Existing_Loans`, `Total_Existing_Loan_Amount`, `Outstanding_Debt`, `Loan_History`, `Loan_Amount_Requested`, `Loan_Term`, `Interest_Rate`, `Bank_Account_History`, `Transaction_Frequency`, `Default_Risk`.
  - **10 Fitur Kategorikal (29 kolom pasca-OHE):** 3 biner (`Gender`, `Loan_Type`, `Co-Applicant`) dan 7 multikelas (`Marital_Status`, `Education`, `Employment_Status`, `Occupation_Type`, `Residential_Status`, `City/Town`, `Loan_Purpose`).
- **Missing Values & Outlier:** 0 *missing values*; outlier IQR (1,5×) terdeteksi pada `Age > 66` (862 baris / 1,66%) dan `Loan_Amount_Requested > 39.110` (896 baris / 1,72%).
- **Distribusi & Skewness (pada `X_train`):** `Loan_History` (`skew = +1,517`), `Credit_Score` (`skew = -0,991`), dan `Age` (`skew = +0,608`) menunjukkan kemiringan nyata, sementara sebagian besar fitur numerik lain mendekati seragam (`|skew| < 0,20`).

---

## 4. Feature Analysis

Seluruh analisis fitur dijalankan **murni pada `X_orig_train` (41.600 baris)** agar tidak terjadi *data leakage* dari `X_test_LOCKED`.

### 4.1 Relevansi Fitur terhadap Target (ANOVA F-Score & Mutual Information)

| Peringkat | Fitur (dari 44 Kolom Pasca-OHE) | ANOVA F-Score | p-value | Mutual Information (n = 8.000) | Korelasi Pearson (r) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | `Credit_Score` | **25.477,383** | 0,000 | **0,233** | +0,616 |
| **2** | `Loan_Amount_Requested` | **14.508,080** | 0,000 | **0,194** | +0,508 |
| **3** | `Annual_Income` | **11.966,130** | 0,000 | **0,160** | +0,473 |
| **4** | `Age` | **1.490,275** | 0,000 | **0,093** | -0,186 |
| **5–44** | 40 kolom lainnya (11 numerik + 29 OHE kategorikal) | < 4,000 | > 0,047 | ≤ 0,004 | \|r\| ≤ 0,006 |

### 4.2 Multikolinearitas Antarfitur (`|r| > 0,50` pada `X_train`)
- `Annual_Income` ↔ `Loan_Amount_Requested`: `|r| = 0,850`
- `Credit_Score` ↔ `Loan_Amount_Requested`: `|r| = 0,704`
- `Annual_Income` ↔ `Credit_Score`: `|r| = 0,652`

### 4.3 Visualisasi Analisis Fitur
Grafik Top 12 `ANOVA F-Score` dan `Mutual Information` tersimpan pada [`../../results/figures/fig2_feature_analysis.png`](../../results/figures/fig2_feature_analysis.png). Temuan utama: sinyal prediktif terkonsentrasi sangat ekstrem pada 4 fitur inti, sementara 40 kolom lainnya bersifat *redundant* atau tidak relevan (*noise*).

---

## 5. Feature Engineering Strategy

Seluruh fitur rekayasa dirancang sebagai operasi **deterministik per baris (*row-wise*)** sehingga bebas *data leakage*. Melengkapi 9 fitur rasio finansial awal (termasuk rumus anuitas EMI standar perbankan), pada Milestone 3 ditambahkan **2 fitur berbasis temuan *Error Analysis***:

### Dokumentasi Fitur Sebelum vs Sesudah Perubahan
- **Sebelum (*Original*):** 25 fitur (15 numerik + 10 kategorikal) → **44 kolom** pasca-OHE.
- **Sesudah (*Engineered M3*):** 36 fitur (26 numerik + 10 kategorikal) → **55 kolom** pasca-OHE.

| Kelompok | Fitur Baru | Rumus Matematis | Informasi yang Diharapkan Ditangkap |
| :--- | :--- | :--- | :--- |
| **9 Fitur Rasio Awal** | `Debt_to_Income_Ratio`, `Loan_to_Income_Ratio`, `Expense_to_Income_Ratio`, `Monthly_Disposable_Income`, `Estimated_Monthly_Installment` (EMI), `Installment_to_Income_Ratio`, `Is_Financial_Deficit`, `Debt_Utilization_Ratio`, `Credit_Risk_Factor` | Termasuk rumus anuitas standar: $\text{EMI} = P \cdot \frac{r(1+r)^n}{(1+r)^n - 1}$, pengaman $\max(\text{Total\_Existing\_Loan\_Amount}, 1.0)$ | Kapasitas bayar bulanan, beban utang relatif terhadap penghasilan, defisit arus kas, dan interaksi skor risiko kredit. |
| **Tambahan M3 (1)** | `Total_Monthly_Obligation_Ratio` | $(\text{Monthly\_Expenses} + \text{EMI}) / (\text{Annual\_Income} / 12)$ | Total tekanan arus kas bulanan (pengeluaran rutin + cicilan pinjaman baru) terhadap pendapatan bulanan. |
| **Tambahan M3 (2)** | `Is_Employment_Anomaly` | $\mathbb{I}(\text{Unemployed} \land \text{Occupation} \in \{\text{Salaried, Professional, Business}\})$ | Menandai secara eksplisit anomali kontradiksi data sintetis yang menyumbang 15,38% galat OOF pada M1. |

---

## 6. Feature Selection Method

- **Metode yang Dipilih:** **Model-Based Feature Selection (`SelectFromModel`)** [1] dengan estimator `ExtraTreesClassifier(n_estimators=50, max_depth=8, class_weight='balanced', random_state=42)` [4] dan ambang batas `threshold='mean'`.
- **Alasan Pemilihan:** Mampu menangkap interaksi non-linear antarfitur (mengungguli filter univariat biasa), cepat dieksekusi, dan dapat dibungkus langsung di dalam `Pipeline` Scikit-Learn sehingga proses *fitting* seleksi fitur dilakukan **ulang di dalam setiap *training fold* CV** (100% bebas *data leakage*).
- **Fitur yang Dipertahankan vs Dihilangkan (Inspeksi pada `X_train`):**
  - **Exp C (Selected dari Original — 44 → 4 fitur, reduksi 90,9%):** Dipertahankan `['Age', 'Annual_Income', 'Credit_Score', 'Loan_Amount_Requested']`; 40 kolom (11 numerik non-informatif + 29 kategori OHE) dihilangkan.
  - **Exp D (Selected dari Engineered — 55 → 10 fitur, reduksi 81,8%):** Dipertahankan 4 fitur inti + 6 fitur rekayasa (`Debt_to_Income_Ratio`, `Loan_to_Income_Ratio`, `Expense_to_Income_Ratio`, `Monthly_Disposable_Income`, `Is_Financial_Deficit`, `Credit_Risk_Factor`); 45 kolom lainnya dihilangkan.

---

## 7. Experimental Design

- **4 Kondisi Konfigurasi Fitur yang Dibandingkan:**
  - **Exp A:** *Original Features* (44 kolom pasca-OHE).
  - **Exp B:** *Engineered Features* (55 kolom pasca-OHE).
  - **Exp C:** *Selected Features* (`Original` + `SelectFromModel` di dalam `Pipeline`, 4 fitur).
  - **Exp D:** *Engineered + Selected Features* (`Engineered` + `SelectFromModel` di dalam `Pipeline`, 10 fitur).
- **Protokol Validasi:** Stratified 5-Fold Cross-Validation pada `X_train` (41.600 sampel, `RANDOM_STATE = 42`), `X_test_LOCKED` tetap dikunci.
- **Metrik Konsisten:** `Train ROC-AUC`, `Val ROC-AUC (Mean ± Std)`, `Gap ROC-AUC`, `Val Accuracy`, `Val F1-Macro`, `Val PR-AUC`, `Jumlah Fitur`, dan `Waktu CV (s)`.

---

## 8. Comparative Feature Experimentation

| Model | Eksperimen | Jml Fitur | Train AUC | Val AUC (Mean ± Std) | Gap AUC | Val Acc | Val F1-Macro | Val PR-AUC | Waktu CV (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Extra Trees (d=10, reg)** | Exp A: Original | 44 | 0,9039 | 0,8204 ± 0,0044 | 0,0835 | 0,8497 | 0,8295 | **0,8467** | 12,95 |
| **Extra Trees (d=10, reg)** | **Exp B: Engineered** | 55 | 0,8857 | **0,8208 ± 0,0040** | **0,0649** | 0,8496 | 0,8293 | 0,8458 | 14,47 |
| **Extra Trees (d=10, reg)** | Exp C: Selected (Orig+SFM) | 4 | 0,9092 | 0,8187 ± 0,0037 | 0,0906 | 0,8497 | 0,8295 | 0,8419 | 13,54 |
| **Extra Trees (d=10, reg)** | Exp D: Eng + Selected (SFM) | 10 | 0,8899 | 0,8174 ± 0,0031 | 0,0726 | 0,8497 | 0,8295 | 0,8393 | 14,91 |
| **Random Forest (d=8, reg)** | Exp A: Original | 44 | 0,8970 | 0,8192 ± 0,0030 | 0,0778 | 0,8497 | 0,8295 | 0,8424 | 12,56 |
| **Random Forest (d=8, reg)** | **Exp B: Engineered** | 55 | 0,8896 | **0,8200 ± 0,0027** | 0,0696 | 0,8497 | 0,8295 | 0,8438 | 18,11 |
| **Random Forest (d=8, reg)** | Exp C: Selected (Orig+SFM) | 4 | 0,8855 | 0,8193 ± 0,0044 | **0,0662** | 0,8497 | 0,8295 | 0,8426 | 15,09 |
| **Random Forest (d=8, reg)** | Exp D: Eng + Selected (SFM) | 10 | 0,8934 | 0,8168 ± 0,0028 | 0,0766 | 0,8497 | 0,8295 | 0,8400 | 18,99 |
| **XGBoost (d=4, reg)** | Exp A: Original | 44 | 0,8802 | 0,8175 ± 0,0055 | 0,0628 | 0,8497 | 0,8295 | 0,8399 | 8,76 |
| **XGBoost (d=4, reg)** | Exp B: Engineered | 55 | 0,8829 | 0,8165 ± 0,0027 | 0,0664 | 0,8497 | 0,8295 | 0,8394 | 10,27 |
| **XGBoost (d=4, reg)** | **Exp C: Selected (Orig+SFM)** | **4** | 0,8555 | **0,8200 ± 0,0044** | **0,0356** | 0,8497 | **0,8295** | **0,8433** | 11,27 |
| **XGBoost (d=4, reg)** | Exp D: Eng + Selected (SFM) | 10 | 0,8663 | 0,8163 ± 0,0048 | 0,0500 | 0,8497 | 0,8295 | 0,8380 | 12,52 |
| **Logistic Regression** | Exp A: Original | 44 | 0,8182 | 0,8166 ± 0,0046 | 0,0016 | 0,8497 | 0,8294 | 0,8420 | 4,91 |
| **Logistic Regression** | Exp B: Engineered | 55 | 0,8184 | 0,8164 ± 0,0044 | 0,0020 | 0,8497 | 0,8295 | 0,8415 | 6,96 |
| **Logistic Regression** | **Exp C: Selected (Orig+SFM)** | **4** | 0,8170 | **0,8168 ± 0,0045** | **0,0002** | 0,8497 | **0,8295** | 0,8421 | 7,21 |
| **Logistic Regression** | Exp D: Eng + Selected (SFM) | 10 | 0,8171 | 0,8169 ± 0,0046 | 0,0003 | 0,8497 | 0,8295 | 0,8422 | 2,79 |

Visualisasi perbandingan `Val ROC-AUC` dan `Gap ROC-AUC` lintas keempat eksperimen tersimpan pada [`../../results/figures/fig5_m3_exp_abcd.png`](../../results/figures/fig5_m3_exp_abcd.png).

---

## 9. Results and Discussion

1. **Apakah *Feature Engineering* meningkatkan performa?**  
   Tidak secara seragam. `Exp B` hanya memberi kenaikan sangat tipis pada *Extra Trees* (`0,8204 → 0,8208`) dan *Random Forest* (`0,8192 → 0,8200`), namun justru menurunkan *XGBoost* (`0,8175 → 0,8165`) dan *Logistic Regression* (`0,8166 → 0,8164`) karena fitur turunan berkolinear kuat dengan fitur induknya.
2. **Apakah *Feature Selection* memberikan manfaat?**  
   **Ya, manfaat paling signifikan muncul pada `XGBoost` dan `Logistic Regression`:** pada `XGBoost`, `Exp C (4 fitur)` menaikkan `Val ROC-AUC` (`0,8175 → 0,8200`), menaikkan `Val PR-AUC` (`0,8399 → 0,8433`), sekaligus **memangkas `Gap ROC-AUC` hampir separuhnya dari `0,0628` menjadi `0,0356`**. Pada `Logistic Regression`, `Gap ROC-AUC` turun menjadi `0,0002`.
3. **Apakah jumlah fitur berkurang dan model menjadi lebih sederhana?**  
   **Ya, sangat drastis.** `Exp C` mengurangi dimensi sebesar **90,9%** (`44 → 4` fitur numerik inti) tanpa perlu *one-hot encoding* 29 kolom kategorikal, sehingga inferensi produksi jauh lebih ringkas dan cepat.
4. **Apakah performa meningkat secara konsisten?**  
   Performa diskriminasi tetap konsisten pada *plateau* dataset (`Val ROC-AUC 0,817–0,821`, `Val F1-Macro 0,8295`), sementara **pengendalian *overfitting* (`Gap ROC-AUC`) dan efisiensi dimensi meningkat secara konsisten** pada `Exp C` untuk `XGBoost`, `Random Forest`, dan `Logistic Regression`.

---

## 10. Model Improvement Decision

Berdasarkan bukti eksperimen pada Bagian 8–9, ditetapkan keputusan konfigurasi fitur untuk tahap pengembangan berikutnya (Milestone 4):
1. **Konfigurasi Utama — `Exp C` (4 Fitur Inti Terpilih: `Age`, `Annual_Income`, `Credit_Score`, `Loan_Amount_Requested`):** Dipilih untuk `XGBoost`, `Random Forest`, `Logistic Regression`, serta eksplorasi representasi lanjutan & kalibrasi probabilitas pada Milestone 4 karena memangkas 90,9% dimensi, bebas *noise* kategorikal, dan menekan `Gap ROC-AUC` ke `0,0356` (XGBoost) dan `0,0002` (LR).
2. **Konfigurasi Pembanding Khusus — `Exp B` (55 Kolom Engineered):** Dipertahankan khusus sebagai baseline pembanding untuk `Extra Trees` (`Val ROC-AUC = 0,8208`) yang memperoleh regularisasi implisit dari *random feature subsampling* pada ruang fitur lebih besar.

---

## 11. Limitations and Next-Stage Plan

### Keterbatasan Milestone 3
- Ketiga fitur finansial teratas (`Credit_Score`, `Loan_Amount_Requested`, `Annual_Income`) masih memiliki multikolinearitas tinggi (`|r| = 0,652–0,850`).
- Probabilitas prediksi model pohon belum dievaluasi kualitas kalibrasinya (*Brier Score* dan *Log-Loss*) dan masih memakai `StandardScaler` yang sensitif terhadap outlier.
- Penghapusan atribut demografis `Gender` dan `Marital_Status` pada `Exp C` tidak otomatis menjamin bebas *proxy bias*.

### Rencana Tahap Berikutnya (Milestone 4 — Pertemuan 11)
- Mengeksplorasi representasi data tahan-outlier (`QuantileTransformer` + `SplineTransformer` + *Pairwise Interactions*) pada 4 fitur inti.
- Menerapkan kalibrasi probabilitas (`CalibratedClassifierCV` — *Isotonic Regression*) [5] untuk memperbaiki *overconfident probabilities* serta membandingkannya terhadap *Heterogeneous Stacking Ensemble* menggunakan metrik `ROC-AUC`, `PR-AUC`, `Brier Score`, dan `Log-Loss`.

---

## 12. References

1. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD, 785–794.
3. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
4. Geurts, P., Ernst, D., & Wehenkel, L. (2006). *Extremely Randomized Trees*. Machine Learning, 63(1), 3–42.
5. Niculescu-Mizil, A., & Caruana, R. (2005). *Predicting Good Probabilities with Supervised Learning*. ICML, 625–632.
6. Loan Approval Synthetic Dataset (`data/raw/Loan Dataset.csv`). Repository Proyek Kelompok A10: https://github.com/CallMeVinX/machine_learning.
