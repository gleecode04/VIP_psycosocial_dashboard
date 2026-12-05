"""Feature sets and candidate model pipelines evaluated for posture forecasting.

Every entry is deliberately regularized / shallow: with 133 windows pooled
across 6 participants and a Leave-One-Participant-Out evaluation, a model
with much flexibility will memorize individual participants' posture habits
instead of learning a pattern that transfers to someone new.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from posture_ml.windows import EXTENDED_FEATURES, PATHWAY_FEATURES

RANDOM_STATE = 42

FEATURE_SETS: dict[str, list[str]] = {
    "pathway": PATHWAY_FEATURES,
    "extended": EXTENDED_FEATURES,
}


def _build_logreg(c: float) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
            ),
        ]
    )


def _build_random_forest() -> Pipeline:
    return Pipeline(
        [
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=4,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            )
        ]
    )


def _build_gradient_boosting() -> Pipeline:
    return Pipeline(
        [
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=100,
                    max_depth=2,
                    learning_rate=0.05,
                    subsample=0.8,
                    random_state=RANDOM_STATE,
                ),
            )
        ]
    )


def _build_svm() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=RANDOM_STATE),
            ),
        ]
    )


class BalancedSampleWeightClassifier(BaseEstimator, ClassifierMixin):
    """Wraps an estimator whose fit() takes no class_weight: passes
    compute_sample_weight("balanced") as sample_weight instead. Needed for
    GradientBoostingClassifier, which has no class_weight parameter."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        self.classes_ = np.unique(y)
        self.estimator_.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


def _build_balanced_gradient_boosting() -> Pipeline:
    return Pipeline(
        [
            (
                "model",
                BalancedSampleWeightClassifier(
                    GradientBoostingClassifier(
                        n_estimators=100,
                        max_depth=2,
                        learning_rate=0.05,
                        subsample=0.8,
                        random_state=RANDOM_STATE,
                    )
                ),
            )
        ]
    )


def _build_random_forest_high_weighted(high_weight: float) -> Pipeline:
    return Pipeline(
        [
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=4,
                    min_samples_leaf=5,
                    class_weight={0: 1, 1: 1, 2: high_weight},
                    random_state=RANDOM_STATE,
                ),
            )
        ]
    )


# name -> zero-argument factory, so every CV fold gets a freshly initialized
# (unfit) pipeline instead of a shared, partially-fit one.
MODEL_BUILDERS: dict[str, Callable[[], Pipeline]] = {
    "logreg_c1.0": lambda: _build_logreg(1.0),
    "logreg_c0.3": lambda: _build_logreg(0.3),
    "random_forest": _build_random_forest,
    "gradient_boosting": _build_gradient_boosting,
    "svm_rbf": _build_svm,
    "gradient_boosting_balanced": _build_balanced_gradient_boosting,
    "random_forest_high3": lambda: _build_random_forest_high_weighted(3),
    "random_forest_high4": lambda: _build_random_forest_high_weighted(4),
}
