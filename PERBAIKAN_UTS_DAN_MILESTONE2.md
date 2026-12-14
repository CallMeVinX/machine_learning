# Catatan Perbaikan Evaluasi UTS & Ringkasan Implementasi Milestone 2 (Pertemuan 9)

**Proyek:** Prediksi Persetujuan Pinjaman (*Loan Approval*)  
**Tim:** Alvin, James, Vera  
**File Terkait:** [`machinelearning.ipynb`](machinelearning.ipynb) | [`README.md`](README.md)

Dokumen ini merangkum secara terstruktur seluruh **kesalahan yang ditemukan berdasarkan catatan evaluasi UTS**, **perbaikan serta penambahan metodologis yang telah diterapkan**, dan **rangkuman lengkap pekerjaan Milestone 2 (Pertemuan 9)** sebagai acuan sebelum melanjutkan ke Milestone 3 (Pertemuan 10).

---

## Bagian A: Audit & Tindak Lanjut 5 Catatan Evaluasi UTS

### 1. Validitas Eksperimen (*Independensi Data Testing*)

* **Catatan Evaluasi:** Memastikan data testing benar-benar independen dan tidak ikut memengaruhi proses pengembangan maupun pemilihan model.
* **Kesalahan Sebelumnya:**
  * Data uji (`X_test`, `y_test`) dipakai berulang kali di berbagai tahap pengembangan: evaluasi baseline (Bagian 6), evaluasi Decision Tree (Bagian 7), evaluasi `class_weight` & HistGradientBoosting (Bagian 8), perbandingan 5 model (Bagian 9.1 & Bagian 10), perhitungan `permutation_importance` (Bagian 9.2), serta pembedahan *Error Analysis* (Bagian 9.4).
  * Akibatnya, keputusan pengembangan dan pemilihan model secara tidak langsung dipengaruhi oleh data uji (*test set leakage*).
* **Perbaikan & Penambahan yang Dilakukan:**
  * Data uji 20% (10.400 sampel) dipisahkan di awal dengan stratifikasi dan **dikunci sebagai `X_test_LOCKED` / `y_test_LOCKED`**. Variabel ini **tidak pernah dipanggil** pada `fit()`, `predict()`, maupun `predict_proba()` di seluruh fase Milestone 1 dan Milestone 2.
  * Seluruh evaluasi baseline, audit *class imbalance*, perbandingan model, *Learning/Validation Curve*, dan *Error Analysis* dipindahkan ke **Stratified 5-Fold Cross-Validation** dan prediksi **Out-of-Fold (OOF)** murni pada `X_train` (41.600 sampel).
  * Perhitungan *Permutation Feature Importance* dipindahkan ke **Internal Validation Split (80:20 dari `X_train`, $n = 8.320$)** sehingga `X_test_LOCKED` tetap steril hingga evaluasi akhir setelah Milestone 3–4 selesai.
  * Korelasi fitur rekayasa pada Bagian 5.2 juga dihitung **hanya pada `X_train`**, bukan pada seluruh dataset.

---

### 2. Pemahaman Overfitting (*Konsistensi Accuracy vs Learning Curve*)

* **Catatan Evaluasi:** Laporan sebelumnya menyimpulkan model tidak mengalami *overfitting* berdasarkan akurasi training dan testing, padahal *learning curve* menunjukkan kesenjangan besar antara performa training dan validation.
* **Kesalahan Sebelumnya:**
  * Bagian 10 sebelumnya menyimpulkan *"Generalization Gap yang ketat (< 0.45%)"* hanya dengan melihat `Train Accuracy` (0.8587) vs `Test Accuracy` (0.8511), sehingga bertentangan dengan *Learning Curve* di Bagian 9.3 yang menunjukkan `Train ROC-AUC` ~0.975–0.995 vs `Val ROC-AUC` ~0.818.
  * *Validation Curve* sebelumnya juga menghitung transformasi preprocessing di luar *cross-validation* (`rf_pipe.named_steps['preprocessor'].transform(X_train)` sebelum masuk `validation_curve`), yang berisiko *preprocessing leakage*.
* **Perbaikan & Penambahan yang Dilakukan:**
  * Seluruh tabel evaluasi kini menampilkan **`Train ROC-AUC`, `Val ROC-AUC`, dan `Gap ROC-AUC`** secara berdampingan dengan **`Train Acc`, `Val Acc`, dan `Gap Acc`**.
  * Pada Bagian 8.3 dibuat visualisasi **3-panel berdampingan**: *Learning Curve ROC-AUC*, *Learning Curve Accuracy*, dan *Validation Curve `max_depth`* (dijalankan dengan `Pipeline` penuh `classifier__max_depth` agar 100% bebas *leakage*).
  * **Penjelasan Konseptual yang Konsisten:**
    * Pada `Random Forest (max_depth=12)` (100% *training fold*, $n = 27.733$): `Gap Accuracy` hanya `+0.0021` (`0.8518` vs `0.8497`), tetapi `Gap ROC-AUC` mencapai **`+0.1556`** (`0.9743` vs `0.8187`).
    * *Accuracy* hanya mengevaluasi keputusan biner di satu ambang batas ($p \ge 0.50$), sedangkan *ROC-AUC* mengevaluasi peringkat (*ranking*) probabilitas di seluruh ambang batas. Pohon sedalam `max_depth=12` menghafal *noise* probabilitas data latih sehingga **terbukti mengalami overfitting (*high variance*) pada estimasi probabilitas**.
    * *Validation Curve* membuktikan `Val ROC-AUC` mencapai puncak di **`max_depth=8` (`0.821`)**, sementara kedalaman `10–20` menaikkan `Train ROC-AUC` hingga `0.993` (`Gap = 0.175`) tanpa menaikkan skor validasi (`0.817–0.819`).
  * Sebagai tindak lanjut nyata di Milestone 2, regularisasi `Random Forest (max_depth=8, min_samples_leaf=10)` dan `Extra Trees (max_depth=10, min_samples_leaf=5)` berhasil **memangkas `Gap ROC-AUC` lebih dari separuhnya (dari `0.155` menjadi `0.071`)** sekaligus menaikkan `Val ROC-AUC` dari `0.817` menjadi `0.820`.

---

### 3. Justifikasi & Validitas Matematis *Feature Engineering*

* **Catatan Evaluasi:** Membuat banyak fitur baru bukan otomatis membuat model lebih baik; pastikan rumus benar secara matematis dan kontribusi fitur dibuktikan melalui eksperimen.
* **Kesalahan Sebelumnya:**
  * **Inkonsistensi rumus antara notebook dan README:** Di notebook tertulis `Credit_Risk_Factor = Default_Risk * (1000 - Credit_Score)` dan `Debt_Utilization_Ratio`, sedangkan di README tertulis `Credit_Risk_Factor = Default_Risk / (Credit_Score + 1)`, `Income_to_Loan_Ratio`, dan `Debt_Burden_Index`.
  * **Rumus cicilan bulanan belum akurat secara finansial:** Sebelumnya memakai bunga flat sederhana `(Loan * (1 + r*t)) / n` (di notebook) atau bahkan tanpa bunga `Loan / Loan_Term` (di README), padahal standar perbankan menggunakan rumus **anuitas majemuk (EMI)**.
  * **Tanpa pembuktian eksperimental:** 9 fitur baru langsung dipakai di semua model tanpa pernah dibandingkan terhadap fitur asli (25 fitur) pada CV.
* **Perbaikan & Penambahan yang Dilakukan:**
  * Rumus `Estimated_Monthly_Installment` diperbaiki menjadi **rumus anuitas standar perbankan (EMI)**:
    $$\text{EMI} = P \cdot \frac{r(1+r)^n}{(1+r)^n - 1}, \quad r = \frac{\text{Interest\_Rate}}{100 \times 12}, \quad n = \text{Loan\_Term}$$
  * Seluruh 9 rumus diseragamkan 100% antara notebook dan `README.md`, dengan justifikasi matematis untuk pengaman pembagian nol (verifikasi data: `Annual_Income` min = `20.009`, `Total_Existing_Loan_Amount` memiliki 2 observasi bernilai `0` sehingga diamankan dengan `np.maximum(..., 1.0)`).
  * **Ditambahkan Uji Eksperimental Justifikasi FE (Bagian 5.2, 5-Fold CV pada `X_train`):**
    * `Logistic Regression`: Original `0.817 ± 0.005` vs +FE `0.816 ± 0.004` (praktis netral).
    * `Random Forest (depth=8)`: Original `0.820 ± 0.004` vs +FE `0.821 ± 0.003` (naik tipis `+0.001`, variansi lebih kecil).
    * `HistGradientBoosting (depth=6)`: Original `0.820 ± 0.005` vs +FE `0.817 ± 0.006` (turun tipis `-0.003` akibat redundansi/kolinearitas).
  * **Kesimpulan Jujur:** Dilaporkan secara objektif bahwa penambahan seluruh 9 fitur sekaligus **tidak otomatis meningkatkan performa semua model**, sehingga menjadi dasar kuat untuk seleksi fitur terstruktur di Milestone 3.

---

### 4. Kualitas Analisis Hasil (*Anti-Overclaim*)

* **Catatan Evaluasi:** Hindari kesimpulan terlalu jauh dari angka, misalnya mengklaim *feature importance* mendekati nol otomatis membuktikan model bebas dari bias.
* **Kesalahan Sebelumnya:**
  * Di Model Card notebook dan `README.md` tertulis: *"Atribut sensitif terlindungi (Gender, Marital_Status) terbukti memiliki Permutation Feature Importance bernilai nol (0.0000), membuktikan bahwa model tidak melakukan diskriminasi demografis."*
  * Pada *Error Analysis* (Bagian 9.4 lama), perhitungan kategori menggunakan `n_residual = total_error - (n_borderline + n_synth + n_outlier)` tanpa memastikan kategori *mutually exclusive*, sehingga berisiko terjadi *double-counting* jika sebuah sampel memenuhi dua kondisi sekaligus.
* **Perbaikan & Penambahan yang Dilakukan:**
  * Klaim *"bebas bias/diskriminasi"* dihapus dan diganti dengan **penjelasan ilmiah yang proporsional** mengenai keterbatasan PFI (risiko *proxy bias* melalui fitur berkorelasi dan ketimpangan performa antar subgrup).
  * **Ditambahkan Audit Awal Disparitas Subgrup pada OOF `X_train` ($n = 41.600$, Bagian 8.4):**
    * **Gender:** `Female` mencatat OOF ROC-AUC `0.810` & Recall Kelas 0 `0.699`, sedangkan `Male` mencatat OOF ROC-AUC `0.824` & Recall Kelas 0 `0.711` (selisih AUC `0.014`, Recall `0.012`).
    * **Marital Status:** `Divorced` mencatat OOF ROC-AUC `0.807` & Recall Kelas 0 `0.682`, lebih rendah dari `Married` (AUC `0.819`, Recall `0.710`) dan `Single` (AUC `0.818`, Recall `0.705`).
    * Bukti empiris ini secara langsung mengonfirmasi bahwa PFI kecil **tidak berarti bebas disparitas**.
  * **Perbaikan *Error Analysis*:** Kategori dibuat **hierarkis dan *mutually exclusive*** dengan `assert` otomatis agar jumlah seluruh kategori tepat sama dengan `total_err` (`6.253` kasus OOF / `100.00%`).

---

### 5. Ketelitian Dokumentasi

* **Catatan Evaluasi:** Setiap angka pada tabel dan grafik harus konsisten dengan hasil eksperimen pada notebook.
* **Kesalahan Sebelumnya:**
  * Beberapa angka pada Markdown interpretasi dan `README.md` tidak sinkron dengan output kode (misalnya PFI lama `0.1557` vs output aktual, serta perbedaan angka antara tabel Milestone 1 dan tabel komprehensif).
  * Terdapat kerusakan sintaks LaTeX di `README.md` lama (misalnya `( = 0.617$)` yang kehilangan simbol `r` dan `$` pembuka).
* **Perbaikan & Penambahan yang Dilakukan:**
  * Seluruh 43 sel [`machinelearning.ipynb`](machinelearning.ipynb) dieksekusi penuh dari awal sampai akhir menggunakan `jupyter nbconvert --execute` dengan **0 error**.
  * Seluruh angka pada 8 sel Markdown interpretasi di notebook dan seluruh tabel di [`README.md`](README.md) diekstrak langsung dan disinkronkan **100% identik** dengan output aktual eksekusi notebook.
  * Seluruh sintaks LaTeX dan penomoran bab di `README.md` telah dirapikan.

---

## Bagian B: Ringkasan Pekerjaan Milestone 2 (Pertemuan 9)

Seluruh komponen wajib Milestone 2 (Slide 1–3) telah diimplementasikan pada **Bagian 9 [`machinelearning.ipynb`](machinelearning.ipynb)** dan didokumentasikan pada **Bagian 7 [`README.md`](README.md)**:

### 1. Review Initial Experiments
* Meninjau ulang hasil 5 model Milestone 1 (`Dummy`, `Logistic Regression`, `Decision Tree d=8`, `Random Forest d=12`, `HistGradientBoosting d=6`) pada protokol baru yang bersih (Stratified 5-Fold CV pada `X_train`).
* Mengidentifikasi kelemahan utama: *overfitting* probabilitas pada `RF d=12` (`Gap ROC-AUC = 0.155`), batas pemisah linear pada `LR`, tingginya variansi/FN pada `Decision Tree` tunggal, dan belum adanya pembanding dari paradigma *regularized gradient boosting* eksplisit maupun *neural network*.

### 2. Additional Model Development
Mengembangkan **4 konfigurasi model Milestone 2** (1 versi terregularisasi dari RF + 3 kandidat tambahan dari paradigma berbeda):

| Model Tambahan (M2) | Paradigma | Alasan Pemilihan | Parameter Utama |
| :--- | :--- | :--- | :--- |
| **Random Forest (d=8, reg)** | *Regularized Bagging* | Menguji langsung perbaikan *overfitting* `RF d=12` berdasarkan puncak *Validation Curve*. | `n_estimators=100, max_depth=8, min_samples_leaf=10, class_weight='balanced'` |
| **Extra Trees (d=10, reg)** | *Extremely Randomized Bagging* | Pengacakan ambang split meredam variansi & memorisasi *noise* data sintetis. | `n_estimators=150, max_depth=10, min_samples_leaf=5, class_weight='balanced'` |
| **XGBoost (d=4, reg)** | *Regularized Gradient Boosting* | Standar industri data tabular dengan penalti L2 eksplisit, subsampling baris/kolom, dan `scale_pos_weight`. | `n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, min_child_weight=10` |
| **MLP Neural Network** | *Feedforward Neural Network (Non-Tree)* | Menguji batas keputusan non-linear halus dengan regularisasi L2 dan *early stopping* internal. | `hidden_layer_sizes=(64, 32), activation='relu', alpha=0.01, batch_size=256, max_iter=50, early_stopping=True` |

### 3. Comparative Experimentation (5-Fold CV pada `X_train`, `X_test_LOCKED` Tetap Independen)

| Model | Tahap | Train AUC | Val AUC (Mean ± Std) | Gap AUC | Val Acc | Val F1-Macro | Val PR-AUC | OOF Prec (0) | OOF Rec (0) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Most Frequent) | Base | 0.500 | 0.500 ± 0.000 | 0.000 | 0.642 | 0.391 | 0.642 | 0.000 | 0.000 |
| Logistic Regression | M1 | 0.818 | 0.816 ± 0.004 | **0.002** | 0.850 | **0.830** | 0.842 | 0.850 | 0.705 |
| Decision Tree (d=8) | M1 | 0.840 | 0.812 ± 0.004 | 0.028 | 0.844 | 0.824 | 0.832 | 0.836 | 0.704 |
| Random Forest (d=12) | M1 | 0.972 | 0.817 ± 0.002 | 0.155 | 0.850 | 0.829 | 0.840 | 0.850 | 0.705 |
| HistGradientBoosting (d=6) | M1 | 0.896 | 0.817 ± 0.006 | 0.079 | 0.850 | 0.829 | 0.841 | 0.850 | 0.705 |
| **Random Forest (d=8, reg)** | **M2** | 0.891 | **0.820 ± 0.003** | 0.071 | 0.850 | **0.830** | 0.844 | 0.850 | 0.705 |
| **Extra Trees (d=10, reg)** | **M2** | 0.892 | **0.820 ± 0.004** | 0.071 | 0.850 | 0.829 | **0.846** | 0.850 | 0.705 |
| **XGBoost (d=4, reg)** | **M2** | 0.882 | 0.817 ± 0.004 | 0.065 | 0.850 | **0.830** | 0.840 | 0.850 | 0.705 |
| **MLP Neural Network** | **M2** | 0.845 | 0.816 ± 0.003 | **0.028** | 0.849 | 0.828 | 0.839 | 0.850 | 0.702 |

*(Dilengkapi visualisasi 2-panel di Bagian 9.4 notebook: bar chart `Val ROC-AUC (Mean ± Std)` dan grafik perbandingan `Gap ROC-AUC vs Gap Accuracy`.)*

### 4. Result Analysis & Keterbatasan
* **Kandidat Terbaik:** `Extra Trees (d=10, reg)` dan `Random Forest (d=8, reg)` meraih **Val ROC-AUC tertinggi (`0.820`)** dengan `Extra Trees` unggul pada **Val PR-AUC (`0.846`)** dan `RF (d=8, reg)` unggul pada stabilitas (`±0.003`) serta **Val F1-Macro (`0.830`)**.
* **Perbandingan Paradigma:** *Randomized Bagging* lebih tahan terhadap *noisy labels* dari data sintetis dibanding *Gradient Boosting* (`XGBoost` `0.817`, `HGB` `0.817`). `MLP Neural Network` memiliki *overfitting* paling kecil di antara model non-linear (`Gap ROC-AUC = 0.028`).
* **Keterbatasan:** Konvergensi seluruh paradigma di `0.816–0.820` ROC-AUC menandakan adanya *irreducible noise* dari artefak data sintetis; seluruh 34 fitur (53 pasca-encoding) belum melalui *Feature Selection* sistematis; dan ambang keputusan masih default (`0.50`).

### 5. Next-Stage Plan (Pertemuan 10–14)
1. **Milestone 3 (Pertemuan 10):** *Feature Analysis*, *Feature Engineering*, dan *Feature Selection* dengan eksperimen komparatif **Exp A (Original)**, **Exp B (Engineered)**, **Exp C (Selected)**, dan **Exp D (Engineered + Selected)** pada 5-Fold CV `X_train`.
2. **Milestone 4 (Pertemuan 11):** Eksplorasi representasi data lanjutan (`QuantileTransformer`/`PowerTransformer`) dan arsitektur lanjutan (*Calibrated Classifier* / *Stacking Ensemble*).
3. **Pertemuan 12–14:** *Hyperparameter Tuning*, *Cost-Sensitive Threshold Tuning* pada CV, lalu membuka **`X_test_LOCKED` tepat satu kali** untuk evaluasi independen final dan interpretasi SHAP.
