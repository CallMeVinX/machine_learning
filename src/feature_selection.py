"""Leakage-free model-based feature selection helpers (Milestone 3)."""

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel


def get_sfm_selector(random_state: int = 42) -> SelectFromModel:
    """SelectFromModel berbasis ExtraTreesClassifier(max_depth=8, threshold='mean')."""
    return SelectFromModel(
        ExtraTreesClassifier(
            n_estimators=50,
            max_depth=8,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        ),
        threshold="mean",
    )
