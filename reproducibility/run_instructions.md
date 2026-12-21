# Run Instructions (Reproducibility Guide)

1. Kloning repository:
   ```bash
   git clone https://github.com/CallMeVinX/machine_learning.git
   cd machine_learning
   ```
2. Instalasi dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan seluruh notebook secara berurutan (`notebooks/01` hingga `notebooks/09`):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_understanding.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/02_eda.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/03_preprocessing.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/04_baseline_model.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/05_candidate_models.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/06_advanced_experiments.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/07_hyperparameter_tuning.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/08_model_comparison.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/09_final_model_evaluation.ipynb
   ```
