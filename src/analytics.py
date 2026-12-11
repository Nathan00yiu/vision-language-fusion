"""Linear Discriminant Analysis (LDA) for pattern classification and variable relationships."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class LDAReport:
    """Summary of LDA pattern classification and variable relationships."""

    n_samples: int
    n_features: int
    n_classes: int
    classes: list[str]
    explained_variance_ratio: list[float]
    train_accuracy: float
    fisher_separability: float
    top_feature_loadings: pd.DataFrame
    top_variable_correlations: pd.DataFrame


class LDAPatternAnalyzer:
    """Applies LDA to classify user data patterns and quantify variable relationships."""

    def __init__(
        self,
        n_components: int | None = None,
        solver: str = "svd",
        shrinkage: str | float | None = None,
    ) -> None:
        self.n_components = n_components
        self.solver = solver
        self.shrinkage = shrinkage
        self._scaler = StandardScaler()
        self._lda: LinearDiscriminantAnalysis | None = None
        self._feature_names: list[str] = []
        self._classes: list[str] = []

    @property
    def is_fitted(self) -> bool:
        return self._lda is not None

    def fit(
        self,
        features: np.ndarray | pd.DataFrame,
        labels: Sequence[str | int],
        feature_names: Sequence[str] | None = None,
    ) -> LDAReport:
        """Fit the LDA model and return a structured variable-relationship report."""
        if isinstance(features, pd.DataFrame):
            self._feature_names = [str(c) for c in features.columns]
            X = features.to_numpy(dtype=np.float64)
        else:
            X = np.asarray(features, dtype=np.float64)
            if feature_names is not None:
                self._feature_names = [str(f) for f in feature_names]
            else:
                self._feature_names = [f"var_{i}" for i in range(X.shape[1])]

        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError("features must be a 2D array with at least 2 samples.")

        y = np.asarray([str(lbl) for lbl in labels])
        if len(y) != X.shape[0]:
            raise ValueError("Number of labels must match number of feature rows.")

        unique_classes = sorted(set(y.tolist()))
        if len(unique_classes) < 2:
            raise ValueError("LDA requires at least 2 distinct classes.")

        self._classes = unique_classes
        max_components = min(len(unique_classes) - 1, X.shape[1])
        components = (
            min(self.n_components, max_components)
            if self.n_components is not None
            else max_components
        )

        X_scaled = self._scaler.fit_transform(X)
        lda_kwargs: dict = {"n_components": components, "solver": self.solver}
        if self.solver in ("lsqr", "eigen") and self.shrinkage is not None:
            lda_kwargs["shrinkage"] = self.shrinkage

        self._lda = LinearDiscriminantAnalysis(**lda_kwargs)
        if self.solver == "lsqr":
            self._lda.fit(X_scaled, y)
            X_proj = self._lda.decision_function(X_scaled)
            if X_proj.ndim == 1:
                X_proj = np.column_stack([-X_proj, X_proj])
        else:
            X_proj = self._lda.fit_transform(X_scaled, y)
        train_acc = float(self._lda.score(X_scaled, y))

        explained = (
            self._lda.explained_variance_ratio_.tolist()
            if hasattr(self._lda, "explained_variance_ratio_")
            else [1.0 / max(1, components)] * components
        )

        fisher_score = self._compute_fisher_separability(X_proj, y)
        loadings_df = self._build_loadings_table()
        corr_df = self._build_correlation_table(X)

        return LDAReport(
            n_samples=int(X.shape[0]),
            n_features=int(X.shape[1]),
            n_classes=len(unique_classes),
            classes=unique_classes,
            explained_variance_ratio=[float(v) for v in explained],
            train_accuracy=train_acc,
            fisher_separability=fisher_score,
            top_feature_loadings=loadings_df,
            top_variable_correlations=corr_df,
        )

    def transform(self, features: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Project features into the fitted LDA discriminant space."""
        self._ensure_fitted()
        X = features.to_numpy(dtype=np.float64) if isinstance(features, pd.DataFrame) else np.asarray(features, dtype=np.float64)
        X_scaled = self._scaler.transform(X)
        return self._lda.transform(X_scaled)

    def predict(self, features: np.ndarray | pd.DataFrame) -> list[str]:
        """Predict class labels for new data patterns."""
        self._ensure_fitted()
        X = features.to_numpy(dtype=np.float64) if isinstance(features, pd.DataFrame) else np.asarray(features, dtype=np.float64)
        X_scaled = self._scaler.transform(X)
        return [str(lbl) for lbl in self._lda.predict(X_scaled)]

    def predict_proba(self, features: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Return class probability estimates for new data patterns."""
        self._ensure_fitted()
        X = features.to_numpy(dtype=np.float64) if isinstance(features, pd.DataFrame) else np.asarray(features, dtype=np.float64)
        X_scaled = self._scaler.transform(X)
        return self._lda.predict_proba(X_scaled)

    def decision_function(self, features: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Return LDA decision logits aligned with self._classes."""
        self._ensure_fitted()
        X = features.to_numpy(dtype=np.float64) if isinstance(features, pd.DataFrame) else np.asarray(features, dtype=np.float64)
        X_scaled = self._scaler.transform(X)
        scores = self._lda.decision_function(X_scaled)
        if scores.ndim == 1:
            # Binary case: scikit-learn returns a 1D margin for the positive class
            scores = np.column_stack([-scores, scores])
        return scores

    def plot_projection(
        self,
        features: np.ndarray | pd.DataFrame,
        labels: Sequence[str | int],
        title: str = "LDA Discriminant Projection",
    ) -> plt.Figure:
        """Create a 2D (or 1D) scatter plot of samples in LDA space."""
        proj = self.transform(features)
        y = np.asarray([str(lbl) for lbl in labels])

        fig, ax = plt.subplots(figsize=(7, 5), dpi=120)
        for cls in self._classes:
            mask = y == cls
            if proj.shape[1] >= 2:
                ax.scatter(proj[mask, 0], proj[mask, 1], label=cls, alpha=0.8, edgecolors="w", s=55)
            else:
                jitter = np.zeros(np.sum(mask))
                ax.scatter(proj[mask, 0], jitter, label=cls, alpha=0.8, edgecolors="w", s=55)

        ax.set_xlabel("LD1")
        ax.set_ylabel("LD2" if proj.shape[1] >= 2 else "Class Axis")
        ax.set_title(title)
        ax.legend(frameon=True, fontsize=8)
        ax.grid(alpha=0.25, linestyle="--")
        fig.tight_layout()
        return fig

    def _ensure_fitted(self) -> None:
        if self._lda is None:
            raise RuntimeError("LDAPatternAnalyzer must be fitted before calling this method.")

    @staticmethod
    def _compute_fisher_separability(proj: np.ndarray, y: np.ndarray) -> float:
        """Compute ratio of between-class variance to within-class variance in LDA space."""
        overall_mean = proj.mean(axis=0)
        between = 0.0
        within = 0.0
        for cls in np.unique(y):
            cls_pts = proj[y == cls]
            cls_mean = cls_pts.mean(axis=0)
            between += len(cls_pts) * float(np.sum((cls_mean - overall_mean) ** 2))
            within += float(np.sum((cls_pts - cls_mean) ** 2))
        return float(between / max(within, 1e-8))

    def _build_loadings_table(self) -> pd.DataFrame:
        """Rank features by their absolute discriminant scaling magnitude."""
        if hasattr(self._lda, "scalings_"):
            scalings = np.abs(self._lda.scalings_)
        else:
            scalings = np.abs(self._lda.coef_.T)
        importance = scalings.mean(axis=1)
        df = pd.DataFrame(
            {
                "feature": self._feature_names,
                "ld_importance": np.round(importance, 4),
            }
        )
        return df.sort_values("ld_importance", ascending=False).reset_index(drop=True)

    def _build_correlation_table(self, X: np.ndarray, top_k: int = 10) -> pd.DataFrame:
        """Return the strongest pairwise variable correlations."""
        if X.shape[1] < 2:
            return pd.DataFrame(columns=["var_a", "var_b", "pearson_r"])

        corr = np.corrcoef(X, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        rows: list[dict[str, object]] = []
        n_vars = len(self._feature_names)
        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                rows.append(
                    {
                        "var_a": self._feature_names[i],
                        "var_b": self._feature_names[j],
                        "pearson_r": round(float(corr[i, j]), 4),
                    }
                )
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["abs_r"] = df["pearson_r"].abs()
        return (
            df.sort_values("abs_r", ascending=False)
            .drop(columns=["abs_r"])
            .head(top_k)
            .reset_index(drop=True)
        )


def generate_synthetic_pattern_dataset(
    n_samples: int = 180,
    n_features: int = 6,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[str]]:
    """Generate a synthetic multi-class pattern dataset for demo and testing."""
    rng = np.random.default_rng(seed)
    classes = ["Normal_Surface", "Scratch_Defect", "Contamination"]
    per_class = max(2, n_samples // len(classes))

    frames: list[np.ndarray] = []
    labels: list[str] = []
    centers = [
        np.linspace(0.0, 0.5, n_features),
        np.linspace(1.8, -1.2, n_features),
        np.linspace(-1.5, 2.0, n_features),
    ]
    for cls, center in zip(classes, centers):
        pts = rng.normal(loc=center, scale=0.65, size=(per_class, n_features))
        # Introduce controlled correlation between first two variables
        pts[:, 1] = 0.75 * pts[:, 0] + 0.25 * pts[:, 1]
        frames.append(pts)
        labels.extend([cls] * per_class)

    columns = [
        "edge_density",
        "texture_contrast",
        "spectral_entropy",
        "local_variance",
        "gradient_norm",
        "symmetry_score",
    ][:n_features]
    if len(columns) < n_features:
        columns.extend([f"feature_{i}" for i in range(len(columns), n_features)])

    return pd.DataFrame(np.vstack(frames), columns=columns), labels
