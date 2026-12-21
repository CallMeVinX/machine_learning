# Dataset Directory (`data/`)

- `raw/Loan Dataset.csv`: Dataset mentah proyek (52.000 baris × 27 kolom, klasifikasi biner `Loan_Approval_Status`).
- `processed/`: Direktori untuk data terproses (pada proyek ini preprocessing dilakukan *on-the-fly* di dalam `Pipeline` Scikit-Learn pada setiap *training fold* untuk menjamin 0 *data leakage*).
- `external/`: Direktori untuk data eksternal tambahan (tidak digunakan pada proyek ini).
