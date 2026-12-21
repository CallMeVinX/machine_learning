# Laporan Milestone 2 (Pertemuan 9): Pengembangan Model & Eksperimen Komparatif

**Project ID:** A10  
**Judul Proyek:** Prediksi Persetujuan Pinjaman (*Loan Approval*) Berbasis Classical Machine Learning dan Rekayasa Rasio Risiko Finansial  
**Kelas / Kelompok:** IF-A Pagi / Ajarin Dong Puh  
**Anggota:** Alvin Dinata (231111420), James (231111512), Vera Nataria (231110030)  
**Notebook Terkait:** [`../../notebooks/05_candidate_models.ipynb`](../../notebooks/05_candidate_models.ipynb) | **Data Log:** [`../../experiments/candidate_models/m2_candidate_comparison.csv`](../../experiments/candidate_models/m2_candidate_comparison.csv)

---

## 1. Review Initial Experiments

### 1.1 Tinjauan Hasil Baseline dan Kandidat Milestone 1
Pada Milestone 1 (dievaluasi ulang secara valid menggunakan **Stratified 5-Fold Cross-Validation & Out-of-Fold pada `X_train`**, n = 41.600, sementara `X_test_LOCKED` 10.400 sampel tetap dikunci):
- **DummyClassifier (`most_frequent`):** Val Accuracy `0,642`, Val ROC-AUC `0,500`, Val F1-Macro `0,391`, OOF Recall Kelas 0 `0,000` (membuktikan *Accuracy Paradox*).
- **Logistic Regression (`class_weight='balanced'`):** Val ROC-AUC `0,816 ± 0,004`, Gap ROC-AUC `0,002`, Val Accuracy `0,850`, Val F1-Macro `0,830`, OOF Recall Kelas 0 `0,705`.
- **Decision Tree (`max_depth=8, balanced`):** Val ROC-AUC `0,812 ± 0,004`, Gap ROC-AUC `0,028`, Val Accuracy `0,844`, OOF Precision Kelas 0 terendah (`0,836`).
- **Random Forest (`max_depth=12, balanced`):** Val ROC-AUC `0,817 ± 0,002`, tetapi Train ROC-AUC `0,972` (**Gap ROC-AUC = `0,155`**).
- **HistGradientBoosting (`max_depth=6, balanced`):** Val ROC-AUC `0,817 ± 0,006`, Gap ROC-AUC `0,079`, Val Accuracy `0,850`.

### 1.2 Kelemahan & Keterbatasan Eksperimen Sebelumnya
1. **Overfitting Probabilitas pada Random Forest (`max_depth=12`):** *Learning Curve* dan *Validation Curve* membuktikan bahwa meskipun `Gap Accuracy` kecil (`0,002`), `Gap ROC-AUC` mencapai `0,155` karena pohon terlalu dalam menghafal *noise* data sintetis.
2. **Keterbatasan Kapasitas Model Dasar:** `Logistic Regression` sangat stabil tetapi terbatas pada batas pemisah linear; `Decision Tree` tunggal kaku dan rentan *False Negative*; sedangkan `HistGradientBoosting` bawaan belum dibandingkan dengan paradigma *boosting* terregularisasi eksplisit maupun arsitektur non-pohon.
3. **Redundansi Fitur:** Seluruh 34 fitur (53 kolom pasca-encoding) masih digunakan bersama tanpa seleksi fitur.

### 1.3 Aspek yang Dikembangkan pada Milestone 2
- Menerapkan regularisasi struktural langsung pada Random Forest (`max_depth=8, min_samples_leaf=10`) berdasarkan puncak *Validation Curve*.
- Menambahkan **tiga kandidat model baru dari paradigma berbeda** (*Extremely Randomized Bagging*, *Regularized Gradient Boosting*, dan *Feedforward Neural Network*) serta membandingkan seluruh 9 model secara *apple-to-apple* pada protokol evaluasi konsisten.

---

## 2. Additional Model Development

Selain versi terregularisasi dari Random Forest, dikembangkan tiga kandidat model tambahan yang relevan dengan karakteristik data tabular finansial berdimensi campuran dan mengandung *noise* sintetis:

| No | Model Kandidat Tambahan | Paradigma Algoritma | Alasan Pemilihan | Konfigurasi & Parameter Utama |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Random Forest (Regularized)** | *Regularized Bagging* | Menguji langsung perbaikan *overfitting* `RF (d=12)` berdasarkan puncak *Validation Curve* (`depth=8`). | `n_estimators=100`, `max_depth=8`, `min_samples_leaf=10`, `class_weight='balanced'`, `random_state=42` |
| **2** | **Extra Trees Classifier** | *Extremely Randomized Bagging* | Pengacakan ambang split pada tiap node menurunkan variansi dan *overfitting* probabilitas pada data sintetis ber-*noise*. | `n_estimators=150`, `max_depth=10`, `min_samples_leaf=5`, `class_weight='balanced'`, `random_state=42` |
| **3** | **XGBoost Classifier** | *Regularized Gradient Boosting* | Standar industri data tabular finansial dengan regularisasi L2 (`reg_lambda`), subsampling baris/kolom, serta `scale_pos_weight` untuk *class imbalance*. | `n_estimators=150`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=3.0`, `min_child_weight=10`, `scale_pos_weight=n_neg/n_pos`, `eval_metric='logloss'`, `random_state=42` |
| **4** | **MLP Classifier** | *Feedforward Neural Network (Non-Tree)* | Paradigma non-pohon dengan batas keputusan non-linear halus (*smooth boundary*), regularisasi L2 (`alpha`), dan `early_stopping` internal. | `hidden_layer_sizes=(64, 32)`, `activation='relu'`, `alpha=0.01`, `batch_size=256`, `max_iter=50`, `early_stopping=True`, `random_state=42` |

Seluruh model dibungkus dalam `Pipeline` Scikit-Learn dengan `ColumnTransformer` terisolasi (`SimpleImputer` + `StandardScaler` / `OneHotEncoder`) dan dijalankan menggunakan dataset proyek (`data/raw/Loan Dataset.csv`).

---

## 3. Comparative Experimentation

### 3.1 Strategi Evaluasi & Metrik
- **Strategi Validasi Konsisten:** Stratified 5-Fold Cross-Validation dan prediksi Out-of-Fold (OOF) pada `X_train` (41.600 sampel, `RANDOM_STATE = 42`), dengan `X_test_LOCKED` (10.400 sampel) tetap independen.
- **Metrik Evaluasi:** `Train vs Val ROC-AUC` & `Gap ROC-AUC` (diskriminasi & audit overfitting), `Val PR-AUC`, `Train vs Val Accuracy`, `Val F1-Macro`, serta `OOF Precision` dan `OOF Recall` Kelas 0 (deteksi risiko kredit macet).

### 3.2 Tabel Perbandingan Komprehensif (9 Model — M1 vs M2)

| Model | Tahap | Train AUC | Val AUC (Mean ± Std) | Gap AUC | Train Acc | Val Acc | Gap Acc | Val F1-Macro | Val PR-AUC | OOF Prec (0) | OOF Rec (0) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Most Frequent) | Base | 0,500 | 0,500 ± 0,000 | 0,000 | 0,642 | 0,642 | 0,000 | 0,391 | 0,642 | 0,000 | 0,000 |
| Logistic Regression | M1 | 0,818 | 0,816 ± 0,004 | **0,002** | 0,850 | 0,850 | 0,000 | **0,830** | 0,842 | 0,850 | 0,705 |
| Decision Tree (d=8) | M1 | 0,840 | 0,812 ± 0,004 | 0,028 | 0,853 | 0,844 | 0,008 | 0,824 | 0,832 | 0,836 | 0,704 |
| Random Forest (d=12) | M1 | 0,972 | 0,817 ± 0,002 | 0,155 | 0,851 | 0,850 | 0,002 | 0,829 | 0,840 | 0,850 | 0,705 |
| HistGradientBoosting (d=6) | M1 | 0,896 | 0,817 ± 0,006 | 0,079 | 0,850 | 0,850 | 0,000 | 0,829 | 0,841 | 0,850 | 0,705 |
| **Random Forest (d=8, reg)** | **M2** | 0,891 | **0,820 ± 0,003** | 0,071 | 0,850 | 0,850 | 0,000 | **0,830** | 0,844 | 0,850 | 0,705 |
| **Extra Trees (d=10, reg)** | **M2** | 0,892 | **0,820 ± 0,004** | 0,071 | 0,850 | 0,850 | 0,001 | 0,829 | **0,846** | 0,850 | 0,705 |
| **XGBoost (d=4, reg)** | **M2** | 0,882 | 0,817 ± 0,004 | 0,065 | 0,850 | 0,850 | 0,000 | **0,830** | 0,840 | 0,850 | 0,705 |
| **MLP Neural Network** | **M2** | 0,845 | 0,816 ± 0,003 | **0,028** | 0,849 | 0,849 | 0,001 | 0,828 | 0,839 | 0,850 | 0,702 |

### 3.3 Visualisasi Perbandingan
Grafik perbandingan `Validation ROC-AUC (Mean ± Std)` dan `Audit Overfitting (Gap ROC-AUC vs Gap Accuracy)` tersimpan pada [`../../results/figures/fig4_m2_comparison.png`](../../results/figures/fig4_m2_comparison.png).

---

## 4. Result Analysis

1. **Model Terbaik Berdasarkan Metrik yang Dipilih:**
   - **Extra Trees (`max_depth=10, min_samples_leaf=5`)** dan **Random Forest Regularized (`max_depth=8, min_samples_leaf=10`)** mencatat performa generalisasi terbaik dengan **Val ROC-AUC = `0,820`** (Extra Trees unggul pada **Val PR-AUC = `0,846`**, sedangkan RF Regularized memiliki stabilitas antar-fold lebih rapat `±0,003` dan **Val F1-Macro = `0,830`**).
   - Keduanya berhasil **memangkas *overfitting* probabilitas lebih dari separuhnya** dibandingkan `Random Forest (d=12)` dari Milestone 1 (`Gap ROC-AUC` turun dari `0,155` menjadi `0,071`) sambil menaikkan `Val ROC-AUC` dari `0,817` menjadi `0,820`.
2. **Analisis Kelebihan, Kelemahan, & Penyebab Perbedaan Kinerja:**
   - **Randomized Bagging (`Extra Trees` & `RF Reg`):** Paling sesuai terhadap *label noise* data sintetis karena pengacakan split dan pembatasan daun meredam memorisasi *noise*. Kelemahan: masih tersisa celah *variance* moderat (`Gap = 0,071`) dan interpretabilitas lebih rendah dari model linear.
   - **Regularized Gradient Boosting (`XGBoost d=4` & `HGB d=6`):** `XGBoost` menekan `Gap ROC-AUC` menjadi `0,065` (lebih ketat dari HGB `0,079`) dengan `Val F1-Macro = 0,830`. Namun pada ruang 53 fitur yang banyak mengandung fitur redundant/kolinear dan *noisy labels*, *boosting* cenderung lebih sensitif terhadap *noise* dibanding *bagging*.
   - **MLP Neural Network:** Menunjukkan pengendalian *overfitting* terbaik di antara model non-linear (`Gap ROC-AUC = 0,028`, `Std = 0,003`) berkat `early_stopping` dan L2 `alpha=0,01`, meski `OOF Recall Kelas 0` sedikit lebih rendah (`0,702`) karena tanpa bobot kelas eksplisit.
   - **Logistic Regression:** `Gap ROC-AUC` paling minim (`0,002`), sangat kompetitif sebagai pembanding linear.
3. **Keterbatasan Eksperimen:**
   - Seluruh paradigma model berkumpul pada *plateau* Val ROC-AUC `0,816–0,820`, yang mengindikasikan adanya *irreducible noise* dari artefak data sintetis.
   - Seluruh 34 fitur (53 kolom pasca-encoding) belum melalui seleksi fitur sistematis.
   - Probabilitas model pohon masih belum terkalibrasi dan keputusan masih menggunakan ambang default (`0,50`).

---

## 5. Next-Stage Plan (Pertemuan 10–14)

1. **Pertemuan 10 (Milestone 3 — Feature Analysis, Engineering, & Feature Selection):**
   - Melakukan analisis relevansi fitur (`ANOVA F-Score`, `Mutual Information`, dan multikolinearitas) murni pada `X_train`.
   - Menjalankan eksperimen komparatif **Exp A (Original)**, **Exp B (Engineered)**, **Exp C (Selected)**, dan **Exp D (Engineered + Selected)** dengan seleksi fitur bebas *leakage* (`SelectFromModel`) di dalam `Pipeline` CV.
2. **Pertemuan 11 (Milestone 4 — Advanced Modeling & Data Representation):**
   - Mengeksplorasi representasi tahan-outlier (`QuantileTransformer`, `SplineTransformer`), kalibrasi probabilitas (`CalibratedClassifierCV`), dan *Heterogeneous Stacking Ensemble*.
3. **Pertemuan 12 (Milestone 5 — Deep Diagnostic Evaluation):**
   - Menjalankan 6 eksperimen diagnostik (*Error Distribution*, *Segment-Based Performance*, *Threshold Sensitivity*, *ROC/PR Curves*, *Learning Curve*, dan *Robustness* terhadap *Gaussian noise*).
4. **Pertemuan 13 (Milestone 6 — Hyperparameter Tuning & Final Model Selection):**
   - Melakukan `RandomizedSearchCV` / `GridSearchCV` pada 3 keluarga algoritma berbeda dengan `scoring='neg_log_loss'` dan menetapkan 1 model final multi-kriteria.
5. **Pertemuan 14 (Milestone 7 — Final Blind Evaluation, Explainability, & Reproducibility):**
   - Membuka `X_test_LOCKED` tepat satu kali untuk evaluasi final independen, interpretasi global & lokal (PFI, PDP/ICE, Local Cases), audit *fairness* final, serta pengemasan artefak produksi & dokumentasi *reproducibility*.
