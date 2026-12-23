# Laporan Milestone 4 (Pertemuan 11): Pengembangan Model & Representasi Data Lanjutan

**Project ID:** A10  
**Judul Proyek:** Prediksi Persetujuan Pinjaman (*Loan Approval*) Berbasis Classical Machine Learning dan Rekayasa Rasio Risiko Finansial  
**Kelas / Kelompok:** IF-A Pagi / Ajarin Dong Puh  
**Anggota:** Alvin Dinata (231111420), James (231111512), Vera Nataria (231110030)  
**Notebook Terkait:** [`../../notebooks/06_advanced_experiments.ipynb`](../../notebooks/06_advanced_experiments.ipynb) | **Data Log:** [`../../experiments/model_comparison/m4_advanced_experiments.csv`](../../experiments/model_comparison/m4_advanced_experiments.csv)

---

## 1. Project Overview and Previous Findings

Proyek A10 memprediksi status persetujuan pinjaman (`Loan_Approval_Status`: `1 = Disetujui`, `0 = Ditolak`) pada `Loan Dataset.csv` [6] (52.000 baris × 27 kolom). Pada Milestone 1–3, tim telah menyelesaikan perumusan masalah, audit kualitas data sintetis, penerapan protokol *Strict Test-Set Isolation* (`X_test_LOCKED` 20% / 10.400 sampel dikunci), perbandingan 9 kandidat model pada Milestone 2, serta *Feature Analysis* dan *Feature Selection* bebas *leakage* pada Milestone 3 yang memangkas dimensi sebesar 90,9% (`44 → 4` fitur inti).

---

## 2. Diagnose Current Model (Tinjauan Kritis Milestone 2 & Milestone 3)

Berdasarkan hasil Milestone 2 dan Milestone 3 (Stratified 5-Fold CV pada `X_train`, n = 41.600):
1. **Model Terbaik Sebelumnya:**
   - **`XGBoost (d=4, reg)` + `Exp C` (4 Fitur Inti Terpilih):** `Val ROC-AUC = 0,8200 ± 0,0044`, `Val PR-AUC = 0,8433`, `Gap ROC-AUC = 0,0356`, `Val F1-Macro = 0,8295` (paling ringkas dengan reduksi 90,9% dimensi).
   - **`Extra Trees (d=10, reg)` + `Exp B` (55 Kolom Engineered):** `Val ROC-AUC = 0,8208 ± 0,0040`, `Val PR-AUC = 0,8458`, `Gap ROC-AUC = 0,0649`.
2. **Kelemahan & Pola Kesalahan yang Ditemukan:**
   - **Probabilitas *Overconfident* (Belum Terkalibrasi):** *Error Analysis* sebelumnya mengungkap hanya 0,03% sampel galat berada di rentang probabilitas `0,42–0,58`. Untuk *credit risk scoring* dan *cost-sensitive thresholding*, probabilitas yang tidak terkalibrasi (Brier Score & Log-Loss tinggi) menjadi kelemahan serius.
   - **Sensitivitas Outlier & Keterbatasan Linear:** `StandardScaler` sensitif terhadap outlier ekstrem (`Age > 66`, `Loan_Amount_Requested > 39.110`), sedangkan `Logistic Regression` linear (`Val ROC-AUC = 0,8168`) belum memanfaatkan representasi kurva non-linear.
   - **Pendekatan yang Belum Dieksplorasi:** Transformasi distribusi tahan-outlier (`QuantileTransformer`), basis kurva non-linear (`SplineTransformer` + *Pairwise Interactions*), kalibrasi probabilitas (*Isotonic Regression*), dan *Heterogeneous Stacking Ensemble* lintas paradigma.

---

## 3. Advanced Representation & Modeling Strategy

Untuk menjawab keterbatasan di atas, dirancang tiga pendekatan lanjutan menggunakan 4 fitur inti (`Age`, `Annual_Income`, `Credit_Score`, `Loan_Amount_Requested`) yang dibandingkan secara adil terhadap dua baseline terbaik dari Milestone 3:

| Eksperimen | Representasi Data | Arsitektur Model | Tujuan Evaluasi |
| :--- | :--- | :--- | :--- |
| **Exp A1 (Previous Best 1)** | `StandardScaler` (4 Fitur Inti) | `XGBoost (d=4, reg)` [2] | Baseline utama dari Milestone 3 (`Exp C`). |
| **Exp A2 (Previous Best 2)** | `StandardScaler` + OHE (55 Kolom Eng) | `Extra Trees (d=10, reg)` [4] | Baseline pembanding dari Milestone 3 (`Exp B`). |
| **Exp B (Improved Representation)** | `QuantileTransformer(normal)` + `SplineTransformer(n_knots=6, deg=3)` + `PolynomialFeatures(interaction)` | `LogisticRegression(C=0.1, balanced)` [1] | Menguji apakah representasi non-linear tahan-outlier meningkatkan kapasitas model linear sambil menjaga *variance* minimal. |
| **Exp C (Calibrated Model)** | `QuantileTransformer(normal)` (4 Fitur Inti) | `CalibratedClassifierCV(XGBoost, method='isotonic', cv=3)` [2], [5] | Memperbaiki kualitas kalibrasi probabilitas (*Brier Score* & *Log-Loss*) tanpa mengorbankan diskriminasi ROC-AUC. |
| **Exp D (Stacking Ensemble)** | Heterogen (4 Fitur Inti) | `StackingClassifier(XGBoost + ExtraTrees + Spline-LR → LR)` [1] | Menguji apakah penggabungan 3 paradigma meningkatkan generalisasi dibanding model tunggal terkalibrasi. |

---

## 4. Experimental Design & Evaluation Metrics

- **Protokol Validasi:** Stratified 5-Fold Cross-Validation dan prediksi Out-of-Fold (OOF) pada `X_train` (41.600 sampel, `RANDOM_STATE = 42`). Seluruh transformator (`QuantileTransformer`, `SplineTransformer`, kalibrator) diisolasi di dalam `Pipeline` Scikit-Learn [1] sehingga 100% bebas *data leakage*, sementara `X_test_LOCKED` (10.400 sampel) tetap dikunci.
- **Metrik Evaluasi:** Selain `Val ROC-AUC (Mean ± Std)`, `Gap ROC-AUC`, `Val PR-AUC`, `Val F1-Macro`, dan `OOF Recall Kelas 0`, ditambahkan dua metrik khusus kualitas probabilitas: **OOF Brier Score** dan **OOF Log-Loss** (semakin rendah semakin baik) serta **Waktu Komputasi (s)**.

---

## 5. Comparative Experimentation Results

| Eksperimen | Train AUC | Val AUC (Mean ± Std) | Gap AUC | Val PR-AUC | Val F1-Macro | OOF Brier Score | OOF Log-Loss | OOF Rec (0) | Waktu (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp A1: Prev Best (XGB + Top-4)** | 0,8555 | 0,8200 ± 0,0044 | 0,0356 | 0,8433 | 0,8295 | 0,1348 | 0,4468 | 0,7052 | **1,20** |
| **Exp A2: Prev Best (ET + Eng-55)** | 0,8857 | **0,8208 ± 0,0040** | 0,0649 | **0,8458** | 0,8293 | 0,1433 | 0,4653 | 0,7051 | 12,55 |
| **Exp B: Quantile+Spline+LR (Top-4)** | 0,8268 | 0,8178 ± 0,0025 | **0,0090** | 0,8396 | 0,8253 | 0,1388 | 0,4649 | **0,7057** | 30,26 |
| **Exp C: Quantile+Calibrated XGB (Top-4)** | 0,8532 | **0,8196 ± 0,0049** | **0,0336** | 0,8426 | **0,8295** | **0,1277** | **0,4233** | 0,7052 | **3,54** |
| **Exp D: Stacking Ensemble (Top-4)** | 0,8853 | 0,8192 ± 0,0047 | 0,0662 | 0,8414 | 0,8295 | 0,1278 | 0,4235 | 0,7052 | 48,17 |

### Visualisasi Kalibrasi & Perbandingan Metrik
Grafik *Calibration Curve (Reliability Diagram)* dan perbandingan `OOF Log-Loss` vs `Gap ROC-AUC` tersimpan pada [`../../results/figures/fig6_m4_calibration.png`](../../results/figures/fig6_m4_calibration.png).

---

## 6. Result Analysis (*Do Not Just Report the Highest Score*)

1. **Apakah model baru memberikan peningkatan performa?**  
   Pada metrik diskriminasi murni (`Val ROC-AUC`), seluruh pendekatan tetap berada di batas *plateau* dataset (`0,8178–0,8208`), dengan `Exp A2 (Extra Trees + Eng-55)` unggul sangat tipis secara nominal (`0,8208`). Namun, **pada metrik kualitas probabilitas (*calibration*), `Exp C (Quantile + Isotonic-Calibrated XGBoost)` memberikan peningkatan substansial**: **OOF Brier Score turun drastis dari `0,1348` (Exp A1) / `0,1433` (Exp A2) menjadi `0,1277`**, dan **OOF Log-Loss turun dari `0,4468` / `0,4653` menjadi `0,4233`**, selaras dengan literatur kalibrasi model *boosting* [5].
2. **Apakah representasi data baru lebih sesuai?**  
   **Ya.** `QuantileTransformer` + *Isotonic Calibration* (`Exp C`) menghasilkan probabilitas yang paling dekat dengan garis diagonal kalibrasi ideal sambil menurunkan `Gap ROC-AUC` menjadi `0,0336`. Sementara itu, representasi `Quantile + B-Spline + Pairwise Interactions` (`Exp B`) menaikkan performa `Logistic Regression` (`0,8168 → 0,8178`) dengan **standar deviasi antar-fold terendah (`±0,0025`)**, `Gap ROC-AUC` terendah di antara model non-linear (`0,0090`), dan `OOF Recall Kelas 0` tertinggi (`0,7057`).
3. **Apakah peningkatan performa konsisten?**  
   Peningkatan kalibrasi (`Brier = 0,1277`, `Log-Loss = 0,4233`) dan kestabilan generalisasi (`Gap = 0,0336`) pada `Exp C` konsisten di seluruh prediksi Out-of-Fold 5-Fold CV (`n = 41.600`).
4. **Apakah kompleksitas model meningkat?**  
   `Exp C` hanya menambah lapisan kalibrasi *isotonic* ringan pada 4 fitur inti dengan waktu komputasi sangat efisien (`3,54s`, jauh lebih cepat dibanding `Exp A2` `12,55s` dan `Exp B` `30,26s`). Sebaliknya, `Exp D (Heterogeneous Stacking)` meningkatkan kompleksitas dan waktu komputasi **13,6× lebih lambat dari `Exp C` (`48,17s`)** dengan `Gap ROC-AUC` lebih lebar (`0,0662`) tanpa mengungguli `Exp C` pada metrik mana pun.
5. **Apa kelemahan pendekatan yang digunakan?**  
   - *Isotonic Calibration* (`Exp C`) bersifat non-parametrik (*step function*) sehingga sedikit meningkatkan variansi antar-fold ROC-AUC (`Std = 0,0049` vs `0,0044`).
   - *Stacking Ensemble* (`Exp D`) menambah biaya latih dan *variance* tanpa keuntungan akurasi maupun kalibrasi (temuan negatif yang valid sebagai dasar penolakan berdasarkan prinsip *parsimony*).
   - *Spline + Pairwise Interactions* (`Exp B`) memperluas dimensi suku interaksi internal sehingga memperlambat pelatihan (`30,26s`) dengan `Val F1-Macro` sedikit lebih rendah (`0,8253`).
6. **Model mana yang layak dikembangkan lebih lanjut?**  
   - **Kandidat Utama Menuju P12–P13:** **`Exp C — Quantile + Isotonic-Calibrated XGBoost (4 Fitur Inti)`** karena memadukan diskriminasi tinggi (`0,8196`), kalibrasi terbaik (`Brier = 0,1277`, `Log-Loss = 0,4233`), *overfitting* rendah (`Gap = 0,0336`), kesederhanaan input (4 fitur), dan kecepatan komputasi (`3,54s`).
   - **Kandidat Pembanding (*Low-Variance / Smooth Non-Linear*):** **`Exp B — Quantile + Spline + Logistic Regression (4 Fitur Inti)`** (`Gap = 0,0090`, `Std = 0,0025`).

---

## 7. Limitations and Recommendation for Next Stage (P12–P14)

- **Keterbatasan:** Konvergensi seluruh model pada rentang ROC-AUC `0,818–0,821` mengindikasikan adanya *irreducible noise* pada dataset sintetis; pola kegagalan per segmen dan sensitivitas terhadap *threshold* serta *noise* fitur belum didiagnosis secara mendalam.
- **Rekomendasi Tahap Berikutnya:**
  1. **Milestone 5 (P12 — Deep Diagnostic Evaluation):** Menjalankan 6 eksperimen diagnostik (*Error Distribution*, *Segment-Based Performance*, *Threshold Sensitivity*, *ROC/PR Curves*, *Learning Curve*, dan *Robustness*) pada `Exp C` untuk memetakan kapan dan mengapa model gagal.
  2. **Milestone 6 (P13 — Hyperparameter Tuning):** Menala hyperparameter pada 3 keluarga algoritma (`XGBoost`, `Extra Trees`, `Spline-LR`) dengan `scoring='neg_log_loss'` dan menetapkan 1 model final.
  3. **Milestone 7 (P14 — Final Blind Test):** Membuka `X_test_LOCKED` tepat satu kali untuk evaluasi independen akhir.

---

## 8. References

1. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD, 785–794.
3. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
4. Geurts, P., Ernst, D., & Wehenkel, L. (2006). *Extremely Randomized Trees*. Machine Learning, 63(1), 3–42.
5. Niculescu-Mizil, A., & Caruana, R. (2005). *Predicting Good Probabilities with Supervised Learning*. ICML, 625–632.
6. Loan Approval Synthetic Dataset (`data/raw/Loan Dataset.csv`). Repository Proyek Kelompok A10: https://github.com/CallMeVinX/machine_learning.
