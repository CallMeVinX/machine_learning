# Laporan Milestone 5 (Pertemuan 12): Evaluasi Diagnostik Mendalam Model

**Project ID:** A10  
**Judul Proyek:** Prediksi Persetujuan Pinjaman (*Loan Approval*) Berbasis Classical Machine Learning dan Rekayasa Rasio Risiko Finansial  
**Kelas / Kelompok:** IF-A Pagi / Ajarin Dong Puh  
**Anggota:** Alvin Dinata (231111420), James (231111512), Vera Nataria (231110030)  
**Notebook Terkait:** [`../../notebooks/06_advanced_experiments.ipynb`](../../notebooks/06_advanced_experiments.ipynb) | **Data Log:** [`../../results/error_analysis/m5_segment_credit_score.csv`](../../results/error_analysis/m5_segment_credit_score.csv), [`../../results/tables/m5_threshold_sensitivity.csv`](../../results/tables/m5_threshold_sensitivity.csv), [`../../results/tables/m5_robustness_noise.csv`](../../results/tables/m5_robustness_noise.csv)

---

## 1. Tujuan Diagnosis, Konfigurasi, & Justifikasi Pemilihan Eksperimen

Metrik agregat (`Val ROC-AUC = 0,8196`, `Val Accuracy = 0,850`, `OOF Brier = 0,1277`) dari Milestone 4 merangkum kinerja global, tetapi belum menjawab **kapan model gagal, di segmen mana kegagalan terjadi, dan apa penyebab empirisnya**.

- **Dataset & Problem Statement:** Tetap menggunakan `data/raw/Loan Dataset.csv` [6] (52.000 baris) untuk klasifikasi biner persetujuan kredit (`1 = Disetujui`, `0 = Ditolak`).
- **Kandidat Model yang Didiagnosis:** Kandidat utama dari Milestone 4, yaitu **`Exp C: QuantileTransformer + Isotonic-Calibrated XGBoost`** [1], [2], [5] pada **4 Fitur Inti** (`Age`, `Annual_Income`, `Credit_Score`, `Loan_Amount_Requested`).
- **Protokol Validitas:** Seluruh 6 eksperimen dijalankan **murni pada data latih (`X_train`, n = 41.600)** via prediksi *Out-of-Fold* (OOF) Stratified 5-Fold CV dan *Internal Validation Split* (80:20 dari `X_train`), dengan **`X_test_LOCKED` (10.400 sampel) tetap dikunci**.
- **Justifikasi Pemilihan 6 Area Eksperimen (Klasifikasi Risiko Kredit):** Keenam area wajib klasifikasi dikerjakan penuh (melebihi syarat minimal 4 dari 6): (1) *Error Distribution* untuk membedah FP vs FN yang berdampak finansial asimetris, (2) *Segment-Based Performance* pada segmen `Credit_Score`, `Annual_Income`, dan `Loan_Amount_Requested`, (3) *Threshold Sensitivity* untuk mengevaluasi ambang keputusan berbasis biaya `5×FP + FN`, (4) *ROC & PR Curves* untuk daya pisah dua kelas, (5) *Learning Curve* untuk diagnosis *bias-variance*, dan (6) *Robustness & Stability* terhadap *Gaussian noise* serta variasi *random seed*.

---

## 2. Eksperimen 1 — Error Distribution Analysis (OOF `X_train`, n = 41.600)

- **Tujuan:** Memetakan distribusi prediksi benar (TP/TN) vs salah (FP/FN), mengidentifikasi sampel galat paling ekstrem, dan membandingkan profil fitur antar kategori.
- **Prosedur:** Memisahkan 41.600 prediksi OOF `Exp C` (threshold `0,50`) menjadi TP, TN, FP, dan FN, menghitung statistik rata-rata 4 fitur inti per kategori, serta mengambil 3 kasus *Worst FP* dan 3 kasus *Worst FN*.

### Hasil Tabel 1 — Distribusi & Profil Rata-Rata Fitur Inti (OOF `X_train`)

| Kategori Prediksi | Jumlah (N) | Proporsi (%) | Rata-rata Age | Rata-rata Annual_Income | Rata-rata Credit_Score | Rata-rata Loan_Amount | Rata-rata Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TP (Benar Disetujui)** | 24.837 | 59,70% | 36,99 | 100.043,31 | 774,55 | 25.195,85 | 0,850 |
| **TN (Benar Ditolak)** | 10.512 | 25,27% | 43,43 | 45.029,41 | 450,03 | 11.508,62 | 0,150 |
| **FP (Risiko Macet)** | 4.395 | 10,56% | 36,93 | 99.244,67 | 775,72 | 25.062,40 | 0,850 |
| **FN (Opportunity Loss)** | 1.856 | 4,46% | 43,17 | 44.888,81 | 448,79 | 11.426,21 | 0,150 |

### Hasil Tabel 2 — Contoh 6 Kasus Galat Paling Ekstrem (3 Worst FP & 3 Worst FN)

| Kasus | Age | Annual_Income | Credit_Score | Loan_Amount | Status Kerja / Profesi | Actual | Pred | Prob |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| Worst FP #1 | 44 | 94.851 | 704 | 21.677 | Self-Employed / Business | 0 | 1 | 0,915 |
| Worst FP #2 | 36 | 72.414 | 702 | 20.072 | Unemployed / Business | 0 | 1 | 0,908 |
| Worst FP #3 | 47 | 78.095 | 702 | 20.275 | Employed / Freelancer | 0 | 1 | 0,908 |
| Worst FN #1 | 38 | 33.718 | 479 | 12.620 | Self-Employed / Freelancer | 1 | 0 | 0,090 |
| Worst FN #2 | 52 | 32.108 | 488 | 12.638 | Employed / Business | 1 | 0 | 0,090 |
| Worst FN #3 | 64 | 26.913 | 560 | 5.738 | Self-Employed / Professional | 1 | 0 | 0,094 |

Visualisasi distribusi probabilitas prediksi dan *boxplot* `Credit_Score` per kategori tersimpan pada [`../../results/figures/fig_m5_error_dist.png`](../../results/figures/fig_m5_error_dist.png).

- **Observasi:** Profil rata-rata FP (`Credit_Score = 775,72`, `Income = 99.245`, `Prob = 0,850`) sangat mirip dengan TP (`774,55`, `100.043`, `0,850`); demikian pula FN (`448,79`, `44.889`, `0,150`) sangat mirip dengan TN (`450,03`, `45.029`, `0,150`).
- **Interpretasi & Dugaan Penyebab:** Kesalahan prediksi (15,03% total: 10,56% FP + 4,46% FN) bukan berasal dari batas keputusan yang keliru secara sistematis, melainkan mengindikasikan kuat adanya **~15% *label noise* acak** pada generator data sintetis (misalnya pemohon berprofil sangat prima seperti Worst FP #1 berlabel 0, dan pemohon berprofil rendah seperti Worst FN #1 berlabel 1).

---

## 3. Eksperimen 2 — Segment-Based Performance Analysis (3 Segmentasi Domain)

- **Tujuan:** Menguji apakah performa model merata di seluruh segmen profil finansial atau ada segmen tertentu yang sulit/tidak stabil.
- **Prosedur:** Memecah OOF `X_train` menjadi 3 segmentasi domain kredit: (a) kategori `Credit_Score` (`<580`, `580–669`, `670–739`, `≥740`), (b) kuantil `Annual_Income` (`Q1–Q4`), dan (c) kuantil `Loan_Amount_Requested` (`Q1–Q4`).

### Hasil Tabel 3 — Performa per Segmen `Credit_Score` (OOF `X_train`, n = 41.600)

| Segmen `Credit_Score` | N | Actual Pos Rate | Accuracy | Intra-Seg ROC-AUC | F1-Macro | Recall Kelas 0 | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Poor (< 580)** | 11.524 | 0,150 | 0,850 | 0,501 | 0,459 | 1,000 | 0,128 |
| **Fair (580–669)** | 844 | 0,148 | 0,852 | 0,513 | 0,460 | 1,000 | 0,127 |
| **Good (670–739)** | 7.889 | 0,854 | 0,854 | 0,500 | 0,461 | 0,000 | 0,125 |
| **Very Good/Exc (≥ 740)** | 21.343 | 0,848 | 0,848 | 0,505 | 0,459 | 0,000 | 0,129 |

- **Ringkasan Segmen `Annual_Income` & `Loan_Amount_Requested`:** Pada kuantil pendapatan `Q3` dan `Q4` serta kuantil pinjaman `Q4` (`Actual_Pos_Rate ≈ 85%`), `ROC-AUC` intra-segmen turun ke `0,494–0,507` dan `Recall Kelas 0` ke `0,000–0,030`; sebaliknya, diskriminasi intra-segmen tertinggi muncul di kuantil menengah (`Income Q2`: `AUC = 0,832`, `F1-Macro = 0,837`; `Loan Q2`: `AUC = 0,710`) karena segmen tersebut melintasi ambang `Credit_Score ≈ 670`.

Visualisasi perbandingan performa ketiga segmentasi tersimpan pada [`../../results/figures/fig9_m5_segments.png`](../../results/figures/fig9_m5_segments.png).

- **Observasi:** Di bawah `Credit_Score = 670`, `Actual_Pos_Rate` konstan ~15%; di atas `670`, `Actual_Pos_Rate` konstan ~85%, dengan `ROC-AUC` di dalam tiap segmen hanya `0,500–0,513` (setara tebakan acak).
- **Interpretasi & Dugaan Penyebab:** Pola ini mengindikasikan kuat bahwa proses generatif data sintetis memakai **aturan ambang batas tajam di sekitar `Credit_Score ≈ 670` dengan ~15% *symmetric label noise***. Artinya, segmen `Good` & `Very Good` memiliki `Recall Kelas 0 = 0,000` karena 15% penolakan di segmen tersebut tidak memiliki sinyal pembeda fitur terhadap 85% yang disetujui.

---

## 4. Eksperimen 3 & 4 — Threshold Sensitivity & Diagnostic Curves (ROC & PR)

- **Tujuan:** Menguji sensitivitas FP/FN, Precision, Recall, F1-Macro, dan biaya bisnis (`Cost = 5×FP + 1×FN`) pada variasi threshold `0,20` hingga `0,80`, serta membandingkan kurva ROC dan Precision-Recall antar model M4.
- **Prosedur:** Mengevaluasi 7 nilai threshold pada probabilitas terkalibrasi OOF `Exp C` (`X_train`) dan memplot ROC Curve (`Exp C` vs `Exp A1` vs `Exp B`) serta PR Curve untuk Kelas 1 dan Kelas 0.

### Hasil Tabel 4 — Analisis Sensitivitas Threshold (OOF `X_train`, Rasio Biaya FP:FN = 5:1)

| Threshold | Approval Rate | FP (Macet) | FN (Opp Loss) | Accuracy | Prec (0) | Rec (0) | F1-Macro | Expected Cost (5×FP + FN) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0,20 | 0,704 | 4.443 | 1.844 | 0,849 | 0,850 | 0,702 | 0,828 | 24.059 |
| 0,30 | 0,703 | 4.399 | 1.856 | 0,850 | 0,850 | 0,705 | 0,829 | 23.851 |
| 0,40 | 0,703 | 4.396 | 1.856 | 0,850 | 0,850 | 0,705 | 0,830 | 23.836 |
| **0,50** | **0,703** | **4.395** | **1.856** | **0,850** | **0,850** | **0,705** | **0,830** | **23.831 (Min)** |
| 0,60 | 0,703 | 4.395 | 1.856 | 0,850 | 0,850 | 0,705 | 0,830 | 23.831 |
| 0,70 | 0,703 | 4.395 | 1.858 | 0,850 | 0,850 | 0,705 | 0,830 | 23.833 |
| 0,80 | 0,702 | 4.392 | 1.887 | 0,849 | 0,848 | 0,705 | 0,829 | 23.847 |

Visualisasi sensitivitas threshold, ROC Curve, dan PR Curve tersimpan pada [`../../results/figures/fig_m5_threshold_roc_pr.png`](../../results/figures/fig_m5_threshold_roc_pr.png).

- **Observasi & Interpretasi:** Pergeseran threshold antara `0,30` hingga `0,70` hampir tidak mengubah FP (`4.395–4.399`) maupun FN (`1.856–1.858`), karena probabilitas posterior terkalibrasi terklaster tajam di sekitar `0,15` dan `0,85`. *Expected Cost* minimum dicapai di `threshold = 0,50` (`23.831`). Pada PR Curve, `AP Kelas 1` lebih tinggi daripada `AP Kelas 0` sesuai proporsi kelas 64,2% : 35,8%.

---

## 5. Eksperimen 5 & 6 — Learning Curve & Robustness / Stability Analysis

- **Tujuan:** Mengevaluasi indikasi *underfitting/overfitting* serta kebutuhan tambahan data melalui *Learning Curve*, dan menguji ketahanan model terhadap *Gaussian feature noise* (`0%–30%` std fitur) serta stabilitas lintas 5 *random seeds*.
- **Prosedur:** Menjalankan `learning_curve` (3-Fold CV pada `X_train`, ukuran sampel 10%–100%), lalu menyuntikkan *Gaussian noise* terkontrol hanya pada *Internal Validation Split* (20% dari `X_train`, n = 8.320) dan melatih ulang pada 5 seed (`7, 21, 42, 99, 2026`).

### Hasil Tabel 5 — Learning Curve `Exp C` (3-Fold CV `X_train`) & Robustness (*Internal Val Split*)

| Ukuran Latih (M5-5) | Train AUC | Val AUC | Gap AUC | | Noise Ratio (M5-6) | ROC-AUC | Accuracy | F1-Macro | Brier Score |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2.773 | 0,893 | 0,817 | 0,076 | | **0,00 (Normal)** | **0,823** | **0,852** | **0,832** | **0,126** |
| 9.013 | 0,873 | 0,818 | 0,055 | | 0,05 (5% Std) | 0,825 | 0,841 | 0,821 | 0,132 |
| 15.253 | 0,864 | 0,816 | 0,048 | | 0,10 (10% Std) | 0,827 | 0,830 | 0,812 | 0,138 |
| 21.493 | 0,860 | 0,820 | 0,039 | | 0,20 (20% Std) | 0,818 | 0,808 | 0,791 | 0,150 |
| **27.733 (100%)** | **0,857** | **0,818** | **0,038** | | 0,30 (30% Std) | 0,818 | 0,784 | 0,770 | 0,163 |

- **Stabilitas Lintas 5 *Random Seeds* (`7, 21, 42, 99, 2026`):** `ROC-AUC = 0,8237 ± 0,0010` (`Min = 0,8223`, `Max = 0,8252`); `Brier Score = 0,1261 ± 0,0000`.
- Visualisasi *Learning Curve* dan grafik *Robustness* tersimpan pada [`../../results/figures/fig10_m5_lc_robustness.png`](../../results/figures/fig10_m5_lc_robustness.png).
- **Interpretasi:** `Gap ROC-AUC` menyusut stabil dari `0,076` menjadi `0,038`, sedangkan `Val ROC-AUC` sudah mendatar di `0,817–0,820` sejak 9.000 sampel — menandakan **penambahan data latih tidak akan menembus batas *noise* 15%**. Model sangat stabil lintas seed dan tangguh secara diskriminasi (`ROC-AUC`) hingga *noise* `10%`, namun `Accuracy` dan `Brier Score` mulai terdegradasi pada *noise* `20%–30%`.

---

## 6. Jawaban 7 Pertanyaan Diskusi Milestone 5 & Rencana Optimasi M6

1. **Apa pola kesalahan paling penting yang ditemukan?**  
   Sebanyak `6.251` galat OOF (`15,03%`: `4.395` FP + `1.856` FN) memiliki profil fitur rata-rata yang hampir identik dengan prediksi benarnya (FP vs TP; FN vs TN), mengindikasikan ~15% *irreducible label noise* sintetis.
2. **Apakah ada segmen data dengan performa lebih buruk?**  
   Ya — pada segmen `Credit_Score >= 670`, `Annual_Income Q3–Q4`, dan `Loan_Amount Q4`, `Recall Kelas 0` turun ke `0,000–0,030` dengan `ROC-AUC` intra-segmen `0,494–0,507` karena 15% penolakan di segmen tersebut tersebar acak.
3. **Apakah model menunjukkan *underfitting* atau *overfitting*? Apa buktinya?**  
   Tidak *underfitting*, melainkan *overfitting* ringan yang terkendali: pada M5-5 *Learning Curve*, `Train ROC-AUC` (`0,857`) sedikit di atas `Val ROC-AUC` (`0,818`) dengan `Gap = 0,038` (jauh lebih baik daripada `RF d=12` M1 yang `0,1556`).
4. **Seberapa sensitif model terhadap *threshold*, parameter, atau variasi data?**  
   Sangat *insensitive* terhadap pergeseran threshold di rentang `0,30–0,70` (FP/FN nyaris tetap karena probabilitas posterior terklaster di `0,15` dan `0,85`), namun sensitif pada `Accuracy` & `Brier Score` saat *Gaussian noise* mencapai `20%–30%`.
5. **Apakah model cukup stabil ketika menghadapi variasi data?**  
   Ya, sangat stabil lintas 5 *random seeds* (`ROC-AUC = 0,8237 ± 0,0010`, `Brier = 0,1261 ± 0,0000`) dan menjaga `ROC-AUC >= 0,823` hingga 10% *noise* fitur.
6. **Apa kelemahan utama yang belum terselesaikan?**  
   Masih terdapat celah `Gap ROC-AUC = 0,038` pada `Exp C` (kedalaman `max_depth=4`), ketidakmampuan memisahkan 15% *label noise* di dalam segmen `Credit_Score >= 670`, dan penurunan kalibrasi pada *noise* ekstrem `≥20%`.
7. **Perbaikan apa yang paling berpotensi mengatasi kelemahan tersebut (Rencana Optimasi M6)?**  
   Menjalankan **Hyperparameter Tuning (`RandomizedSearchCV` / `GridSearchCV`) dengan `scoring='neg_log_loss'`** pada **3 keluarga algoritma berbeda** (`XGBoost`, `Extra Trees`, dan `Spline + Logistic Regression`) dengan pencarian pohon lebih dangkal (`max_depth=3–6`) dan regularisasi daun/L1/L2 lebih kuat untuk menekan `Gap ROC-AUC` di bawah `0,020` sambil menjaga kalibrasi optimal.

---

## 7. References

1. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. ACM SIGKDD, 785–794.
3. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
4. Geurts, P., Ernst, D., & Wehenkel, L. (2006). *Extremely Randomized Trees*. Machine Learning, 63(1), 3–42.
5. Niculescu-Mizil, A., & Caruana, R. (2005). *Predicting Good Probabilities with Supervised Learning*. ICML, 625–632.
6. Loan Approval Synthetic Dataset (`data/raw/Loan Dataset.csv`). Repository Proyek Kelompok A10: https://github.com/CallMeVinX/machine_learning.
