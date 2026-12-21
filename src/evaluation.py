"""Evaluation metrics and Stratified 5-Fold CV configuration."""

from sklearn.model_selection import StratifiedKFold

SCORING_CV = {
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",
    "f1_macro": "f1_macro",
    "pr_auc": "average_precision",
}


def get_skf(n_splits: int = 5, random_state: int = 42) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
