# Catatan Perbaikan Evaluasi UTS (Project ID: A10)

**Proyek:** Prediksi Persetujuan Pinjaman (*Loan Approval*)  
**Tim:** Alvin Dinata (231111420), James (231111512), Vera Nataria (231110030)  
**Kelas / Kelompok:** IF-A Pagi / Ajarin Dong Puh  
**Repository:** https://github.com/CallMeVinX/machine_learning

Dokumen ini merangkum secara khusus **kesalahan yang ditemukan berdasarkan 5 catatan evaluasi UTS** beserta **perbaikan dan penambahan metodologis yang telah diterapkan** pada kode dan dokumentasi proyek.

---

## 1. Validitas Eksperimen (*Independensi Data Testing*)

* **Catatan Evaluasi:** Memastikan data testing benar-benar independen dan tidak ikut memengaruhi proses pengembangan maupun pemilihan model.
* **Kesalahan Sebelumnya:**
  * Data uji (`X_test`, `y_test`) dipakai berulang kali pada berbagai tahap pengembangan: evaluasi baseline, evaluasi Decision Tree, evaluasi `class_weight` & HistGradientBoosting, perbandingan model, perhitungan `permutation_importance`, serta pembedahan *Error Analysis*.
  * Akibatnya, keputusan pengembangan dan pemilihan model secara tidak langsung dipengaruhi oleh data uji (*test-set leakage*).
* **Perbaikan yang Dilakukan:**
  * Data uji 20% (10.400 sampel) dipisahkan satu kali di awal dengan stratifikasi dan **dikunci sebagai `X_test_LOCKED` / `y_test_LOCKED`**. Variabel ini tidak pernah digunakan dalam `fit()`, `predict()`, seleksi fitur, diagnosis, maupun pemilihan model selama fase pengembangan.
  * Seluruh evaluasi baseline, audit *class imbalance*, perbandingan model, *Learning/Validation Curve*, dan *Error Analysis* dipindahkan ke **Stratified 5-Fold Cross-Validation** dan prediksi **Out-of-Fold (OOF)** murni pada `X_train` (41.600 sampel).
  * Perhitungan *Permutation Feature Importance* (tahap diagnosis) dipindahkan ke **Internal Validation Split (80:20 dari `X_train`, n = 8.320)** dan korelasi fitur baru dihitung hanya pada `X_train`.

---

## 2. Pemahaman Overfitting (*Konsistensi Accuracy vs Learning Curve*)

* **Catatan Evaluasi:** Laporan sebelumnya menyimpulkan model tidak mengalami *overfitting* berdasarkan akurasi training dan testing, padahal *learning curve* menunjukkan kesenjangan besar antara performa training dan validation.
* **Kesalahan Sebelumnya:**
  * Laporan UTS sebelumnya menyimpulkan *"Generalization Gap yang ketat (< 0,45%)"* hanya berdasarkan `Train Accuracy` vs `Test Accuracy`, yang bertentangan dengan *Learning Curve* ROC-AUC yang menunjukkan kesenjangan ~0,16–0,18.
  * *Validation Curve* sebelumnya juga mentransformasi data di luar *cross-validation*, yang berisiko *preprocessing leakage*.
* **Perbaikan yang Dilakukan:**
  * Seluruh tabel evaluasi menampilkan **`Train ROC-AUC`, `Val ROC-AUC`, dan `Gap ROC-AUC`** berdampingan dengan **`Train Acc`, `Val Acc`, dan `Gap Acc`**.
  * *Learning Curve* ditampilkan berdampingan (**ROC-AUC vs Accuracy**) bersama *Validation Curve* `max_depth` di dalam `Pipeline` penuh (`classifier__max_depth`).
  * **Penjelasan Konsisten:** Pada `Random Forest (max_depth=12)` (n = 27.733), `Gap Accuracy` hanya `+0,0021` (`0,8518` vs `0,8497`), tetapi `Gap ROC-AUC` mencapai **`+0,1556`** (`0,9743` vs `0,8187`). *Accuracy* hanya menilai keputusan biner di threshold `0,50`, sedangkan *ROC-AUC* menilai peringkat probabilitas di seluruh threshold. Dengan demikian, `Random Forest (max_depth=12)` **terbukti mengalami *overfitting* probabilitas**, dan *Validation Curve* mengonfirmasi puncak Val ROC-AUC berada di `max_depth=8` (`0,821`).

---

## 3. Justifikasi & Validitas Matematis *Feature Engineering*

* **Catatan Evaluasi:** Membuat banyak fitur baru bukan otomatis membuat model lebih baik; pastikan rumus benar secara matematis dan setiap fitur memberikan kontribusi yang dibuktikan melalui eksperimen.
* **Kesalahan Sebelumnya:**
  * Terdapat inkonsistensi rumus antara notebook dan `README.md` (misalnya `Credit_Risk_Factor` dan nama fitur turunan yang berbeda).
  * Rumus cicilan bulanan sebelumnya menggunakan bunga flat sederhana atau bahkan tanpa bunga, bukan rumus anuitas standar perbankan.
  * Kesembilan fitur baru langsung digunakan tanpa pernah diuji secara eksperimental terhadap fitur asli pada CV.
* **Perbaikan yang Dilakukan:**
  * Rumus `Estimated_Monthly_Installment` diperbaiki menjadi **rumus anuitas standar perbankan (EMI)**:
    $$\text{EMI} = P \cdot \frac{r(1+r)^n}{(1+r)^n - 1}, \quad r = \frac{\text{Interest\_Rate}}{100 \times 12}, \quad n = \text{Loan\_Term}$$
  * Seluruh 9 rumus diseragamkan 100% antara kode dan dokumentasi, disertai pengaman pembagian nol `np.maximum(..., 1.0)` pada `Debt_Utilization_Ratio` (karena terverifikasi 2 observasi memiliki `Total_Existing_Loan_Amount == 0`).
  * **Uji Eksperimental (5-Fold CV pada `X_train`):** Perbandingan *Original (25 fitur)* vs *Original + FE (34 fitur)* membuktikan hasil campuran: `Logistic Regression` netral (`0,817 → 0,816`), `Random Forest (d=8)` naik tipis (`0,820 → 0,821`, Std `0,004 → 0,003`), dan `HistGradientBoosting (d=6)` turun tipis (`0,820 → 0,817`) akibat kolinearitas—dilaporkan secara jujur tanpa klaim berlebihan.

---

## 4. Kualitas Analisis Hasil (*Anti-Overclaim*)

* **Catatan Evaluasi:** Hindari kesimpulan terlalu jauh dari angka; *feature importance* mendekati nol tidak otomatis membuktikan model bebas dari bias.
* **Kesalahan Sebelumnya:**
  * Model Card dan `README.md` sebelumnya mengklaim bahwa `Permutation Importance ≈ 0` pada `Gender` dan `Marital_Status` membuktikan model tidak melakukan diskriminasi demografis.
  * Pengelompokan kategori *Error Analysis* sebelumnya berpotensi mengalami tumpang tindih (*double-counting*).
* **Perbaikan yang Dilakukan:**
  * Klaim *"bebas bias/diskriminasi"* dihapus dan diganti dengan **Audit Awal Disparitas Subgrup pada OOF `X_train` (n = 41.600)** yang justru menunjukkan selisih performa nyata antar subgrup: `Female` (ROC-AUC `0,810`, Recall Kelas 0 `0,699`) vs `Male` (ROC-AUC `0,824`, Recall `0,711`), serta `Divorced` (ROC-AUC `0,807`, Recall `0,682`) vs `Married` (ROC-AUC `0,819`, Recall `0,710`).
  * Kategori *Error Analysis* diperbaiki menjadi **hierarkis dan *mutually exclusive*** dengan verifikasi `assert` sehingga total proporsi tepat 100,00% (`6.253` kasus OOF).

---

## 5. Ketelitian Dokumentasi

* **Catatan Evaluasi:** Setiap angka pada tabel dan grafik harus konsisten dengan hasil eksperimen pada notebook.
* **Kesalahan Sebelumnya:**
  * Terdapat beberapa perbedaan angka antara output kode notebook, sel Markdown interpretasi, dan `README.md`, serta kesalahan format LaTeX.
* **Perbaikan yang Dilakukan:**
  * Seluruh notebook dieksekusi penuh secara aktual tanpa error, dan seluruh angka pada tabel, grafik, sel Markdown interpretasi, serta `README.md` disinkronkan 100% langsung dari output aktual eksekusi.
