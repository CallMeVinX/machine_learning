# Problem Formulation (Project ID: A10)

## Latar Belakang & Risiko Bisnis
Dalam *credit underwriting*, kesalahan prediksi bersifat asimetris:
- **False Positive (FP):** Pemohon berisiko gagal bayar yang disetujui → potensi kredit macet (*Non-Performing Loan* / NPL).
- **False Negative (FN):** Pemohon layak yang ditolak → potensi *opportunity loss* pendapatan bunga.

## Pertanyaan Penelitian (RQ1–RQ5)
1. **RQ1:** Apakah pipeline ML tervalidasi silang melampaui baseline naif secara signifikan pada ROC-AUC, PR-AUC, F1-Macro, Recall Kelas 0, Brier Score, dan Log-Loss?
2. **RQ2:** Apakah fitur rekayasa finansial dan seleksi fitur bebas *leakage* meningkatkan performa atau menyederhanakan kompleksitas model?
3. **RQ3:** Apa penyebab *overfitting* pada model ensemble awal, dan bagaimana regularisasi serta kalibrasi probabilitas mengatasinya?
4. **RQ4:** Pada segmen data apa model gagal, dan apakah terdapat disparitas performa antar subgrup demografis?
5. **RQ5:** Seberapa konsisten model final pada *Blind Hold-Out Test Set* dan di bawah gangguan *Gaussian noise*?
