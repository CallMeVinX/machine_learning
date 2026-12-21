# Laporan Milestone 7 (Pertemuan 14): Explainability, Reproducibility, & Final Project Integration

**Project ID:** A10  
**Judul Proyek:** Prediksi Persetujuan Pinjaman (*Loan Approval*) Berbasis Classical Machine Learning dan Rekayasa Rasio Risiko Finansial  
**Kelas / Kelompok:** IF-A Pagi / Ajarin Dong Puh  
**Anggota:** Alvin Dinata (231111420), James (231111512), Vera Nataria (231110030)  
**Repository GitHub:** https://github.com/CallMeVinX/machine_learning  
**Notebook Final:** [`../../notebooks/09_final_model_evaluation.ipynb`](../../notebooks/09_final_model_evaluation.ipynb)

---

## 1. Project Overview

Proyek A10 membangun sistem pendukung keputusan awal (*Credit Underwriting Decision Support*) berbasis pembelajaran mesin klasik untuk memprediksi status persetujuan pinjaman (`Loan_Approval_Status`: `1 = Disetujui`, `0 = Ditolak`) pada `Loan Dataset.csv` [8]. Laporan Milestone 7 ini menyatukan seluruh hasil eksperimen dari Milestone 1 hingga Milestone 7, meliputi evaluasi independen final pada *Blind Hold-Out Test Set*, interpretasi model (*explainability*), analisis kesalahan & keterbatasan, uji ketahanan (*robustness*), serta verifikasi *reproducibility*.

- **Problem Statement:** Menyeimbangkan risiko kredit macet (*False Positive*) dan *opportunity loss* (*False Negative*) pada data dengan ketimpangan kelas moderat (64,17% vs 35,83%) sambil menghindari *Accuracy Paradox*, *data leakage*, dan *overfitting* probabilitas.

---

## 2. Dataset and Methodology

- **Dataset:** 52.000 baris × 27 kolom (1 ID `Applicant_ID`, 1 target biner, 15 fitur numerik, 10 fitur kategorikal; 0 *missing values*, 0 duplikat penuh). Ditemukan anomali logika bisnis masif (100% `Existing_Loans == 0` punya utang; 100% `Unemployed` punya profesi formal) yang mencirikan data sintetis.
- **Preprocessing & Feature Engineering:** Seluruh transformasi dibungkus di dalam `Pipeline` Scikit-Learn [1] untuk mencegah *Train-Test Contamination*. Dirancang 9 fitur rasio finansial (termasuk rumus anuitas EMI standar perbankan) + 2 fitur berbasis *Error Analysis* pada M3. Uji eksperimental M3 membuktikan bahwa *Feature Selection* (`SelectFromModel` berbasis `ExtraTreesClassifier` [4] di dalam CV) memangkas **90,9% dimensi** (44 kolom → **4 fitur inti**: `Age`, `Annual_Income`, `Credit_Score`, `Loan_Amount_Requested`) sekaligus meningkatkan kinerja & memangkas *overfitting* XGBoost.
- **Experimental Design (*Strict Test-Set Isolation*):** Stratified Hold-Out Split 80:20 (`X_train = 41.600`, `X_test_LOCKED = 10.400`, `RANDOM_STATE = 42`). Seluruh M1–M6 memakai Stratified 5-Fold CV & OOF pada `X_train`; `X_test_LOCKED` baru dibuka **tepat satu kali** pada Bagian 6 laporan ini.

---

## 3. Baseline and Model Development (Ringkasan M1–M5)

- **Baseline (M1):** `DummyClassifier` membuktikan *Accuracy Paradox* (`Accuracy = 0,642`, `ROC-AUC = 0,500`, `Recall Kelas 0 = 0,000`). `Logistic Regression` menjadi *linear benchmark* stabil (`Val AUC = 0,816`, `Gap = 0,002`). `Random Forest (max_depth=12)` [3] mengalami *overfitting* probabilitas berat (`Gap ROC-AUC = 0,155` vs `Gap Accuracy = 0,002`).
- **Kandidat M2–M4:** Regularisasi (`RF d=8`, `Extra Trees d=10`, `XGBoost d=4` [2], `MLP`) memangkas `Gap` lebih dari separuhnya (`0,071 / 0,065 / 0,028`). Pada M4, penerapan `QuantileTransformer + Isotonic Calibration` [5] pada `XGBoost (Top-4)` memperbaiki `OOF Brier` (`0,1348 → 0,1277`) dan `OOF Log-Loss` (`0,4468 → 0,4233`), mengungguli *Heterogeneous Stacking* yang 13,6× lebih lambat (`48,17s` vs `3,54s`).

---

## 4. Hyperparameter Tuning (Ringkasan M6)

Dilakukan tuning dengan `scoring='neg_log_loss'` (5-Fold CV pada `X_train`) pada 3 keluarga algoritma:
- **Tuned XGBoost (`RandomizedSearchCV`, 15 iter, `42,7s`):** `Best CV Log-Loss = 0,4237`; `max_depth=3, n_estimators=100, learning_rate=0.05, min_child_weight=20, subsample=0.7, colsample_bytree=1.0, reg_lambda=3.0, reg_alpha=1.0`.
- **Tuned Extra Trees (`RandomizedSearchCV`, 12 iter, `33,0s`):** `Best CV Log-Loss = 0,4237`; `n_estimators=250, max_depth=6, min_samples_leaf=40, min_samples_split=20, max_features=0.75`.
- **Tuned Spline + Logistic Regression (`GridSearchCV`, 12 komb, `8,3s`):** `Best CV Log-Loss = 0,4467`; `spline__n_knots=8, clf__C=2.0`.

---

## 5. Model Comparison and Selection

| Model (5-Fold CV & OOF `X_train`, Top-4 Fitur) | Val AUC (Mean ± Std) | Gap AUC | Val F1-Macro | OOF Brier | OOF Log-Loss | OOF Rec (0) | Waktu CV (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline: Logistic Regression | 0,8168 ± 0,0045 | **0,0002** | 0,8295 | 0,1430 | 0,4687 | 0,7052 | **0,28** |
| Tuned XGBoost | 0,8187 ± 0,0044 | 0,0206 | 0,8295 | 0,1278 | 0,4237 | 0,7052 | 1,37 |
| **Tuned XGBoost + Isotonic Cal (MODEL FINAL)** | **0,8195 ± 0,0049** | **0,0189** | **0,8295** | **0,1278** | **0,4235** | **0,7052** | 2,73 |
| Tuned Extra Trees | 0,8180 ± 0,0040 | 0,0228 | 0,8295 | 0,1278 | 0,4237 | 0,7052 | 4,55 |
| Tuned Spline + LogReg | 0,8194 ± 0,0041 | 0,0010 | 0,8247 | 0,1357 | 0,4467 | 0,6932 | 1,67 |

**Justifikasi Model Final:** `Tuned XGBoost + Isotonic Calibration (Top-4)` dipilih secara multi-kriteria karena mencatat `Val ROC-AUC` tertinggi (`0,8195`), kalibrasi terbaik (`OOF Log-Loss = 0,4235`, `Brier = 0,1278`), penurunan `Gap ROC-AUC` sebesar **87,7%** dari `RF d=12` M1 (`0,1550 → 0,0189`), input ringkas 4 fitur, serta waktu CV cepat (`2,73s`).

---

## 6. Final Model Evaluation (`X_test_LOCKED` Dibuka 1×, n = 10.400)

| Tahap Evaluasi | ROC-AUC | PR-AUC | Accuracy | F1-Macro | Brier Score | Log-Loss | Prec (0) | Rec (0) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5-Fold CV Validation (`X_train`, n = 41.600, th = 0,50) | 0,8195 | 0,8404 | 0,8497 | 0,8295 | 0,1278 | 0,4235 | 0,8499 | 0,7052 |
| **BLIND HOLD-OUT TEST (`X_test_LOCKED`, n = 10.400)** | **0,8224** | **0,8468** | **0,8511** | **0,8311** | **0,1268** | **0,4212** | **0,8513** | **0,7081** |

- **Rincian Per Kelas (`X_test_LOCKED`):** Kelas 0 (*Ditolak*, n = 3.727): `Precision = 0,8513`, `Recall = 0,7081`, `F1 = 0,7731`. Kelas 1 (*Disetujui*, n = 6.673): `Precision = 0,8510`, `Recall = 0,9309`, `F1 = 0,8891`.
- Visualisasi *Confusion Matrix* dan *Calibration Curve* Blind Test tersimpan pada [`../../results/figures/fig7_m7_blind_test.png`](../../results/figures/fig7_m7_blind_test.png). Seluruh metrik Blind Test sedikit melampaui estimasi 5-Fold CV, membuktikan generalisasi konsisten bebas *test-set leakage*.

---

## 7. Model Interpretation (*Explainability*)

- **Global Permutation Feature Importance (`X_test_LOCKED`, 15 repetisi) [7]:** `Credit_Score` menjadi kontributor dominan (`PFI = 0,1875 ± 0,0058`), sedangkan `Age` (`0,0001 ± 0,0017`), `Annual_Income` (`-0,0003 ± 0,0018`), dan `Loan_Amount_Requested` (`-0,0008 ± 0,0019`) bernilai mendekati nol saat diacak tunggal akibat multikolinearitas tinggi (`|r| = 0,652–0,850`).
- **Partial Dependence Plots (PDP) [6] & ICE Curves [7]:** Visualisasi pada [`../../results/figures/fig8_m7_pdp_ice.png`](../../results/figures/fig8_m7_pdp_ice.png) memperlihatkan transisi tangga tajam pada `Credit_Score ≈ 670` (probabilitas melonjak dari `~0,15` ke `~0,85`), sedangkan kurva PDP tiga fitur lainnya relatif datar.
- **Local Case Explanation (`X_test_LOCKED`) [7]:** *TP* (`Credit_Score = 701`, `Income = 97.996`, `Prob = 0,904`, `Actual = 1`); *Worst FP* (`Credit_Score = 811`, `Income = 143.318`, `Prob = 0,890`, `Actual = 0`); *Worst FN* (`Credit_Score = 565`, `Age = 67`, `Prob = 0,052`, `Actual = 1`) — mengonfirmasi galat ekstrem berasal dari *label noise* sintetis.

---

## 8. Error and Limitation Analysis

- **Temuan Diagnostik M5 (~15% *Irreducible Label Noise*):** Pada segmen `Credit_Score < 670`, `Actual_Pos_Rate ≈ 15%`, dan pada `≥ 670`, `Actual_Pos_Rate ≈ 85%` dengan `ROC-AUC` intra-segmen `0,500–0,513` (mendekati acak), yang menjelaskan *plateau* akurasi di ~85%.
- **Final Subgroup Fairness Audit (`X_test_LOCKED`, n = 10.400 — *Anti-Overclaim*):**
  - `Gender`: `Female` (`ROC-AUC = 0,827`, `Rec_0 = 0,703`) vs `Male` (`ROC-AUC = 0,817`, `Rec_0 = 0,713`).
  - `Marital_Status`: `Divorced` (`AUC = 0,823`, `Rec_0 = 0,711`), `Married` (`AUC = 0,818`, `Rec_0 = 0,701`), `Single` (`AUC = 0,828`, `Rec_0 = 0,715`).
  - Meskipun `Gender` dan `Marital_Status` tidak masuk ke 4 fitur input, model **tidak diklaim bebas bias** karena risiko *proxy bias* tetap memerlukan pemantauan berkala dan *Human-in-the-Loop*.
- **Keterbatasan Utama:** Dataset bersifat sintetis sehingga model wajib dilatih ulang pada data historis perbankan riil sebelum digunakan di produksi; selain itu, interpretasi lokal belum menggunakan SHAP karena keterbatasan dependensi lingkungan.

---

## 9. Robustness Considerations

| Tingkat *Gaussian Noise* (`X_test_LOCKED`) | Blind Test ROC-AUC | Blind Test Accuracy | Blind Test Brier Score |
| :---: | :---: | :---: | :---: |
| **0,00 (Normal)** | **0,822** | **0,851** | **0,127** |
| 0,05 (5% Std Fitur) | 0,820 | 0,840 | 0,133 |
| 0,10 (10% Std Fitur) | 0,823 | 0,832 | 0,138 |
| 0,20 (20% Std Fitur) | 0,816 | 0,808 | 0,151 |

Model juga terverifikasi sangat stabil lintas 5 *random seeds* (`ROC-AUC = 0,8237 ± 0,0010`, `Brier = 0,1261 ± 0,0000`; grafik pada [`../../results/figures/fig10_m5_lc_robustness.png`](../../results/figures/fig10_m5_lc_robustness.png)).

---

## 10. Reproducibility

- **Lingkungan Terverifikasi (`reproducibility/environment.txt`):** Windows 11, `Python 3.12.3`, `numpy==2.1.3`, `pandas==2.2.3`, `scikit-learn==1.5.2`, `xgboost==2.1.3`, `joblib==1.4.2`.
- **Seed & Artefak:** `RANDOM_STATE = 42` dikunci pada seluruh split, CV, dan estimator. Model final tersimpan di `models/final_model/final_loan_approval_model.joblib` (terverifikasi *reload* identik: `np.allclose == True`).
- **Instruksi Menjalankan Ulang:** Kloning `https://github.com/CallMeVinX/machine_learning`, jalankan `pip install -r requirements.txt`, lalu eksekusi berurutan `notebooks/01_data_understanding.ipynb` hingga `notebooks/09_final_model_evaluation.ipynb` (rincian di `reproducibility/run_instructions.md`).

---

## 11. Conclusion and Future Work

Proyek A10 berhasil membangun pipeline prediksi persetujuan pinjaman yang valid, bebas *data leakage*, ringkas (4 fitur inti, reduksi 90,9%), terkalibrasi baik (`Log-Loss = 0,421`, `Brier = 0,127`), tahan *overfitting* (`Gap = 0,019`), konsisten pada *Blind Hold-Out Test* (`ROC-AUC = 0,822`, `Accuracy = 85,11%`, `F1-Macro = 0,8311`), dan 100% *reproducible*. Untuk *future work*, direkomendasikan pelatihan ulang pada data historis perbankan riil, integrasi SHAP untuk *Adverse Action Notices*, serta pemantauan *drift* dan metrik *fairness* berkala.

---

## 12. References

1. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. ACM SIGKDD, 785–794.
3. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
4. Geurts, P., Ernst, D., & Wehenkel, L. (2006). *Extremely Randomized Trees*. Machine Learning, 63(1), 3–42.
5. Niculescu-Mizil, A., & Caruana, R. (2005). *Predicting Good Probabilities with Supervised Learning*. ICML, 625–632.
6. Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine (PDP)*. Annals of Statistics, 29(5), 1189–1232.
7. Molnar, C. (2022). *Interpretable Machine Learning* (2nd ed.). https://christophm.github.io/interpretable-ml-book/.
8. Loan Approval Synthetic Dataset (`data/raw/Loan Dataset.csv`). Repository Proyek A10: https://github.com/CallMeVinX/machine_learning.

---

## Appendix

- **Repository GitHub:** https://github.com/CallMeVinX/machine_learning
- **Struktur Artefak Lengkap:** `notebooks/01–09 (*.ipynb)`, `src/*.py` (6 modul), `data/raw/Loan Dataset.csv`, `experiments/` (log CSV/JSON M1–M6), `results/` (12 grafik PNG & tabel CSV), `models/final_model/final_loan_approval_model.joblib`, `models/model_config.json`, `docs/`, `reports/` (`perbaikan_uts.md`, `M2`–`M7`, `final_report/`), dan `reproducibility/`.
