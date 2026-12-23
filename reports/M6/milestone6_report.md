# Laporan Milestone 6 (Pertemuan 13): Advanced Hyperparameter Tuning & Final Model Selection

**Notebook Terkait:** [`../../notebooks/07_hyperparameter_tuning.ipynb`](../../notebooks/07_hyperparameter_tuning.ipynb), [`../../notebooks/08_model_comparison.ipynb`](../../notebooks/08_model_comparison.ipynb)  
**Data Log:** [`../../experiments/hyperparameter_tuning/best_hyperparameters.json`](../../experiments/hyperparameter_tuning/best_hyperparameters.json), [`../../experiments/model_comparison/m6_multi_model_comparison.csv`](../../experiments/model_comparison/m6_multi_model_comparison.csv)

---

## 1. Project Identification

| Komponen | Keterangan |
| :--- | :--- |
| **Project ID** | **A10** |
| **Judul Proyek** | Prediksi Persetujuan Pinjaman (*Loan Approval*) Berbasis Classical Machine Learning dan Rekayasa Rasio Risiko Finansial |
| **Kelas / Kelompok** | IF-A Pagi / Ajarin Dong Puh |
| **Anggota Kelompok** | Alvin Dinata (231111420), James (231111512), Vera Nataria (231110030) |
| **Dataset** | `data/raw/Loan Dataset.csv` (52.000 baris × 27 kolom, klasifikasi biner 64,17% Disetujui vs 35,83% Ditolak) |
| **Problem Statement** | Membangun model klasifikasi biner risiko kredit yang akurat, terkalibrasi baik, tahan *overfitting*, dan valid secara metodologis untuk menyeimbangkan risiko kredit macet (FP) dan *opportunity loss* (FN). |

---

## 2. Experimental Baseline (Ringkasan M1–M5)

Sebelum tuning dilakukan, validitas seluruh tahapan M1–M5 telah dipastikan (protokol *Strict Test-Set Isolation* menjaga `X_test_LOCKED` 20% tetap terkunci, seluruh preprocessing & seleksi fitur berada di dalam `Pipeline` CV):
- **Baseline Dipertahankan:** `Logistic Regression (Top-4)` (`Val ROC-AUC = 0,8168 ± 0,0045`, `Gap = 0,0002`, `OOF Brier = 0,1430`, `OOF Log-Loss = 0,4687`).
- **Kandidat Unggulan Sebelum Tuning (M3–M5):**
  - `Exp C (Quantile + Isotonic-Calibrated XGBoost, Top-4)`: `Val ROC-AUC = 0,8196 ± 0,0049`, `Gap = 0,0336`, `OOF Brier = 0,1277`, `OOF Log-Loss = 0,4233`.
  - `Extra Trees (d=10, reg)` pada Engineered 55 kolom: `Val ROC-AUC = 0,8208 ± 0,0040`, `Gap = 0,0649`, `OOF Log-Loss = 0,4653` (kalibrasi lemah).
  - `Quantile + Spline + Logistic Regression (Top-4)`: `Val ROC-AUC = 0,8178 ± 0,0025`, `Gap = 0,0090`, `OOF Log-Loss = 0,4649`.
- **Masukan Diagnostik M5:** Diagnosis *Learning Curve* & segmentasi M5 menunjukkan ~15% *irreducible label noise* di sekitar `Credit_Score ≈ 670` serta celah `Gap ROC-AUC = 0,038` pada `Exp C` (`max_depth=4`). Tuning difokuskan pada pohon lebih dangkal dan regularisasi lebih kuat untuk menekan `Gap` di bawah `0,020`.

---

## 3. Tuning Strategy

Dipilih tiga kandidat dari **tiga keluarga algoritma berbeda** (di luar baseline `Logistic Regression`) agar perbandingan adil dan menyeluruh:
1. **`RandomizedSearchCV` (`n_iter=15`) untuk `XGBoost` (Gradient Boosting):** Ruang pencarian memiliki 8 hyperparameter dengan ribuan kombinasi total; *Random Search* jauh lebih efisien secara komputasi dibanding *Grid Search* penuh sambil tetap menjelajahi area regularisasi kunci (`max_depth`, `min_child_weight`, `reg_lambda`, `reg_alpha`).
2. **`RandomizedSearchCV` (`n_iter=12`) untuk `Extra Trees` (Bagging Ensemble):** Ruang pencarian memiliki 5 hyperparameter (288 kombinasi); *Random Search* cukup untuk menemukan kedalaman dan ukuran daun optimal tanpa membuang waktu komputasi.
3. **`GridSearchCV` (12 kombinasi penuh) untuk `Spline + Logistic Regression` (Non-Tree Additive):** Karena hanya memiliki 2 hyperparameter (`n_knots` dan `C`, total 12 kombinasi), evaluasi eksak seluruh grid sangat cepat (`8,3s`).
- **Metrik Optimasi Tuning (`scoring='neg_log_loss'`):** Dipilih agar proses tuning mengoptimalkan **kualitas probabilitas terkalibrasi sekaligus daya diskriminasi**, bukan sekadar akurasi biner.

---

## 4. Search Space Design

| Kandidat Model | Metode & Anggaran | Hyperparameter & Rentang Nilai (Search Space) |
| :--- | :--- | :--- |
| **1. XGBoost (`QuantileTransformer` + `XGBClassifier`)** | `RandomizedSearchCV` (`n_iter=15`, 5-Fold CV = 75 fits) | `max_depth`: `[3, 4, 5, 6]`; `learning_rate`: `[0.02, 0.05, 0.08, 0.10]`; `n_estimators`: `[100, 150, 220]`; `min_child_weight`: `[5, 10, 20, 30]`; `subsample`: `[0.7, 0.8, 0.9]`; `colsample_bytree`: `[0.7, 0.85, 1.0]`; `reg_lambda`: `[1.0, 3.0, 5.0, 10.0]`; `reg_alpha`: `[0.0, 0.5, 1.0]` |
| **2. Extra Trees (`ExtraTreesClassifier`)** | `RandomizedSearchCV` (`n_iter=12`, 5-Fold CV = 60 fits) | `n_estimators`: `[150, 250]`; `max_depth`: `[6, 8, 10, 12]`; `min_samples_leaf`: `[5, 10, 20, 40]`; `min_samples_split`: `[10, 20, 40]`; `max_features`: `['sqrt', 0.75, 1.0]` |
| **3. Spline-LR (`Quantile` + `SplineTransformer` + `LogReg`)** | `GridSearchCV` (12 kombinasi, 5-Fold CV = 60 fits) | `spline__n_knots`: `[4, 6, 8]`; `clf__C`: `[0.01, 0.1, 0.5, 2.0]` |

---

## 5. Experimental Setup

- **Fitur Input:** 4 Fitur Inti hasil seleksi M3 (`Age`, `Annual_Income`, `Credit_Score`, `Loan_Amount_Requested`).
- **Data Split:** 80% `X_train` (41.600 sampel) untuk seluruh tuning dan validasi; 20% `X_test_LOCKED` (10.400 sampel) **tetap dikunci**.
- **Cross-Validation:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Pipeline Anti-Leakage:** Seluruh `SimpleImputer`, `QuantileTransformer`, `SplineTransformer`, `StandardScaler`, dan kalibrator (`CalibratedClassifierCV(method='isotonic', cv=3)`) dijalankan di dalam `Pipeline` Scikit-Learn.
- **Random State:** `RANDOM_STATE = 42` pada seluruh komponen.

---

## 6. Tuning Results

| Kandidat Tuning | Metode | Waktu Pencarian | Best CV Log-Loss (`-best_score_`) | Ringkasan Temuan |
| :--- | :--- | :---: | :---: | :--- |
| **Tuning 1 — XGBoost (Top-4)** | `RandomizedSearchCV` (15 iter) | 42,7 s | **0,4237** | Pohon dangkal (`max_depth=3`) + regularisasi L1/L2 kuat menekan *overfitting* drastis. |
| **Tuning 2 — Extra Trees (Top-4)** | `RandomizedSearchCV` (12 iter) | 33,0 s | **0,4237** | Pembatasan `max_depth=6` dan `min_samples_leaf=40` memperbaiki Log-Loss dari `0,4653` menjadi `0,4237`. |
| **Tuning 3 — Spline-LR (Top-4)** | `GridSearchCV` (12 komb) | 8,3 s | 0,4467 | `n_knots=8` dan `C=2,0` memperbaiki Log-Loss dari `0,4649` menjadi `0,4467`, namun tetap tertinggal dari model pohon. |

---

## 7. Best Hyperparameter

- **Tuned XGBoost (Top-4 + `QuantileTransformer`):** `max_depth=3`, `n_estimators=100`, `learning_rate=0.05`, `min_child_weight=20`, `subsample=0.7`, `colsample_bytree=1.0`, `reg_lambda=3.0`, `reg_alpha=1.0`, `eval_metric='logloss'`, `random_state=42`. (Kemudian dibandingkan pula dengan tambahan *Isotonic Calibration* `cv=3`.)
- **Tuned Extra Trees (Top-4):** `n_estimators=250`, `max_depth=6`, `min_samples_leaf=40`, `min_samples_split=20`, `max_features=0.75`, `random_state=42`.
- **Tuned Spline + Logistic Regression (Top-4):** `spline__n_knots=8`, `spline__degree=3`, `clf__C=2.0`, `clf__max_iter=1000`, `random_state=42`.

---

## 8. Multi-Model Comparison (Stratified 5-Fold CV & OOF `X_train`, n = 41.600)

| Model | Train AUC | Val AUC (Mean ± Std) | Gap AUC | Val PR-AUC | Val F1-Macro | OOF Brier | OOF Log-Loss | OOF Rec (0) | Waktu CV (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline: Logistic Regression (Top-4) | 0,8170 | 0,8168 ± 0,0045 | **0,0002** | 0,8421 | 0,8295 | 0,1430 | 0,4687 | 0,7052 | **0,28** |
| Tuned XGBoost (Top-4) | 0,8393 | 0,8187 ± 0,0044 | 0,0206 | 0,8411 | 0,8295 | 0,1278 | 0,4237 | 0,7052 | 1,37 |
| **Tuned XGBoost + Isotonic Cal (Top-4)** | 0,8384 | **0,8195 ± 0,0049** | **0,0189** | 0,8404 | **0,8295** | **0,1278** | **0,4235** | **0,7052** | 2,73 |
| Tuned Extra Trees (Top-4) | 0,8408 | 0,8180 ± 0,0040 | 0,0228 | 0,8410 | 0,8295 | 0,1278 | 0,4237 | 0,7052 | 4,55 |
| Tuned Spline + LogReg (Top-4) | 0,8204 | 0,8194 ± 0,0041 | 0,0010 | **0,8441** | 0,8247 | 0,1357 | 0,4467 | 0,6932 | 1,67 |

---

## 9. Final Model Selection

**Model Final Terpilih:** **`Tuned XGBoost + Isotonic Calibration (Top-4 Fitur Inti)`**

### Justifikasi Multi-Kriteria
1. **Performa & Kalibrasi Terbaik:** Meraih `Val ROC-AUC` tertinggi (`0,8195 ± 0,0049`), `Val F1-Macro` tertinggi (`0,8295`), `OOF Recall Kelas 0` (`0,7052`), serta kualitas probabilitas terbaik (`OOF Brier = 0,1278`, `OOF Log-Loss = 0,4235`) yang mendekati batas estimasi empiris *irreducible label noise* (~15%).
2. **Stabilitas & Pengendalian Overfitting:** `Gap ROC-AUC` menyusut ke **`0,0189`** (turun **87,7%** dibandingkan `RF d=12` M1 yang `0,1550`, dan lebih rendah dari `Tuned Extra Trees` `0,0228`).
3. **Efisiensi & Kesederhanaan:** Hanya menggunakan 4 fitur numerik inti tanpa encoding kategorikal 29 kolom, dengan waktu 5-Fold CV hanya **`2,73s`** (lebih cepat dari `Tuned Extra Trees` `4,55s`).
4. **Alasan Menolak Alternatif:** `Tuned Spline + LogReg` memang memiliki `Gap` paling kecil (`0,0010`) dan `PR-AUC` sedikit lebih tinggi (`0,8441`), tetapi kalah nyata pada kalibrasi (`Log-Loss = 0,4467`, `Brier = 0,1357`), `F1-Macro` (`0,8247`), dan `OOF Recall Kelas 0` (`0,6932`).

---

## 10. Limitations & Next Steps (Rencana Milestone 7)

- **Keterbatasan:** Pencarian `RandomizedSearchCV` dibatasi pada 12–15 iterasi demi efisiensi komputasi; performa semua keluarga model tetap dibatasi oleh ~15% *irreducible label noise* sintetis.
- **Rencana Milestone 7:** Membuka **`X_test_LOCKED` (10.400 sampel) tepat satu kali** untuk evaluasi independen akhir model final, melakukan interpretasi global & lokal (Global PFI, PDP/ICE Curves, dan Local Case Explanation), menjalankan audit *fairness* & *robustness* final pada Blind Test, menyimpan artefak `models/final_model/final_loan_approval_model.joblib`, dan memfinalisasi dokumentasi *reproducibility*.
