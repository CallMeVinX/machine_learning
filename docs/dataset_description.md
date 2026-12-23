# Dataset Description (`Loan Dataset.csv`)

- **Dimensi:** 52.000 baris × 27 kolom (1 ID `Applicant_ID`, 1 target biner `Loan_Approval_Status`, 15 fitur numerik, 10 fitur kategorikal).
- **Distribusi Target:** Kelas 1 (Disetujui) = 33.366 (64,17%); Kelas 0 (Ditolak) = 18.634 (35,83%); rasio 1,79:1 (*Mild Imbalance*).
- **Kualitas Data:** 0 *missing value*, 0 duplikat penuh, 52.000 `Applicant_ID` unik.
- **Temuan Data Sintetis:** 100% `Existing_Loans == 0` memiliki utang aktif (17.350 baris); 100% `Unemployed` memiliki profesi formal (10.376 baris); batas keputusan tajam di sekitar `Credit_Score ≈ 670` dengan ~15% *irreducible symmetric label noise*.
