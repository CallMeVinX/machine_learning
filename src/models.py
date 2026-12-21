"""Model definitions for Baseline, Milestone 1-4, and Tuned Final Model (Milestone 6-7)."""

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from xgboost import XGBClassifier


def get_baseline_models(random_state: int = 42) -> dict:
    return {
        "Dummy (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(random_state=random_state, max_iter=1000, class_weight="balanced"),
        "Random Forest (depth=12)": RandomForestClassifier(
            n_estimators=100, max_depth=12, random_state=random_state, class_weight="balanced", n_jobs=-1
        ),
    }


def get_final_tuned_xgb_calibrated_pipeline(best_xgb_params: dict, random_state: int = 42) -> Pipeline:
    """Pipeline model final terpilih: QuantileTransformer + Isotonic-Calibrated Tuned XGBoost."""
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("qt", QuantileTransformer(output_distribution="normal", random_state=random_state)),
        ("clf", CalibratedClassifierCV(
            estimator=XGBClassifier(**best_xgb_params, eval_metric="logloss", random_state=random_state, n_jobs=-1),
            method="isotonic",
            cv=3,
        )),
    ])
