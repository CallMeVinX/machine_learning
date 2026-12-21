# Random State Policy (Project ID: A10)

Seluruh komponen stokastik dikunci menggunakan **`RANDOM_STATE = 42`**:
- `np.random.seed(42)`
- `train_test_split(..., random_state=42, stratify=y)`
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Seluruh estimator (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `ExtraTreesClassifier`, `XGBClassifier`, `MLPClassifier`, `QuantileTransformer`)
- `RandomizedSearchCV(..., random_state=42)` dan `permutation_importance(..., random_state=42)`
