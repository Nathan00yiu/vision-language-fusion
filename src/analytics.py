from pathlib import Path
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def compute_variable_relationships(features: np.ndarray, lda: LinearDiscriminantAnalysis) -> dict:
    """
    Quantify how input embedding dimensions relate to the learned discriminant axes.
    Returns top contributing embedding dimensions per discriminant axis and overall
    inter-class separability statistics.
    """
    scalings = getattr(lda, "scalings_", None)
    if scalings is None or scalings.size == 0:
        return {"top_dimensions_per_axis": [], "mean_abs_loading": 0.0}

    top_dims = []
    num_axes = min(scalings.shape[1], 3)
    for axis_idx in range(num_axes):
        weights = np.abs(scalings[:, axis_idx])
        top_indices = np.argsort(weights)[::-1][:5]
        top_dims.append(
            {
                "axis": f"LD{axis_idx + 1}",
                "top_dims": [int(i) for i in top_indices],
                "top_weights": [float(scalings[i, axis_idx]) for i in top_indices],
            }
        )

    return {
        "top_dimensions_per_axis": top_dims,
        "mean_abs_loading": float(np.mean(np.abs(scalings))),
    }


def run_lda_analysis(
    features: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Fit Linear Discriminant Analysis on normalized visual embeddings to classify
    data patterns and quantify variable relationships.

    features: (N, D) normalized embeddings
    labels: (N,) target class indices
    """
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels)
    unique_classes, counts = np.unique(labels, return_counts=True)
    n_classes = len(unique_classes)
    if n_classes < 2:
        raise ValueError("LDA requires at least 2 distinct classes.")

    max_components = min(n_classes - 1, features.shape[1], 10)
    if np.all(np.std(features, axis=0) < 1e-8):
        raise ValueError("Features have zero variance across all samples; cannot fit LDA.")

    lda = LinearDiscriminantAnalysis(n_components=max_components)

    can_split = (
        0.0 < test_size < 1.0
        and len(labels) >= max(10, n_classes * 2)
        and int(counts.min()) >= 2
    )

    if can_split:
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=test_size, stratify=labels, random_state=random_state
        )
        lda.fit(X_train, y_train)
        train_preds = lda.predict(X_train)
        test_preds = lda.predict(X_test)
        transformed_features = lda.transform(features)
        train_acc = float(accuracy_score(y_train, train_preds))
        test_acc = float(accuracy_score(y_test, test_preds))
        report = classification_report(y_test, test_preds, output_dict=True, zero_division=0)
    else:
        transformed_features = lda.fit_transform(features, labels)
        train_preds = lda.predict(features)
        train_acc = float(accuracy_score(labels, train_preds))
        test_acc = train_acc
        report = classification_report(labels, train_preds, output_dict=True, zero_division=0)

    explained = getattr(lda, "explained_variance_ratio_", np.array([])).tolist()
    relationships = compute_variable_relationships(features, lda)

    return {
        "n_samples": int(len(labels)),
        "n_classes": int(n_classes),
        "n_components": int(max_components),
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "explained_variance_ratio": [float(v) for v in explained],
        "variable_relationships": relationships,
        "report": report,
        "transformed_features": transformed_features,
        "model": lda,
    }


class LDAPatternClassifier:
    """Fitted LDA classifier over CLIP embeddings for interactive pattern classification."""

    def __init__(self, n_components: int | None = None):
        self.n_components = n_components
        self.lda: LinearDiscriminantAnalysis | None = None
        self.class_names: list[str] = []
        self.explained_variance_ratio: list[float] = []

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        class_names: list[str] | None = None,
    ) -> "LDAPatternClassifier":
        features = np.asarray(features, dtype=np.float32)
        labels = np.asarray(labels)
        unique_classes = np.unique(labels)
        if len(unique_classes) < 2:
            raise ValueError("LDA requires at least 2 distinct classes.")

        max_comp = min(len(unique_classes) - 1, features.shape[1], 10)
        n_comp = min(self.n_components, max_comp) if self.n_components else max_comp
        self.lda = LinearDiscriminantAnalysis(n_components=n_comp)
        self.lda.fit(features, labels)
        self.explained_variance_ratio = [
            float(v) for v in getattr(self.lda, "explained_variance_ratio_", [])
        ]

        if class_names is not None:
            self.class_names = list(class_names)
        else:
            self.class_names = [str(c) for c in self.lda.classes_]
        return self

    def predict(self, feature: np.ndarray) -> tuple[str, dict[str, float], np.ndarray]:
        if self.lda is None:
            raise RuntimeError("LDAPatternClassifier must be fitted before calling predict.")
        vec = np.asarray(feature, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)

        probs = self.lda.predict_proba(vec)[0]
        coords = self.lda.transform(vec)[0]
        names = [
            self.class_names[int(cls)] if int(cls) < len(self.class_names) else str(cls)
            for cls in self.lda.classes_
        ]
        scores = {name: float(p) for name, p in zip(names, probs)}
        top_class = names[int(np.argmax(probs))]
        return top_class, scores, coords

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            pickle.dump(self, f)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "LDAPatternClassifier":
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected LDAPatternClassifier, got {type(obj)}")
        return obj


def plot_lda_projection(
    transformed_features: np.ndarray,
    labels: np.ndarray,
    class_names: list[str] | None = None,
    query_point: np.ndarray | None = None,
    title: str = "LDA Embedding Projection",
) -> plt.Figure:
    """Create a 2D (or 1D) matplotlib figure of LDA-transformed embeddings."""
    transformed_features = np.asarray(transformed_features)
    labels = np.asarray(labels)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=120)

    unique_labels = np.unique(labels)
    n_dims = transformed_features.shape[1]

    for lbl in unique_labels:
        mask = labels == lbl
        name = (
            class_names[int(lbl)]
            if class_names is not None and int(lbl) < len(class_names)
            else f"Class {lbl}"
        )
        if n_dims >= 2:
            ax.scatter(
                transformed_features[mask, 0],
                transformed_features[mask, 1],
                label=name,
                alpha=0.75,
                s=36,
            )
        else:
            ax.scatter(
                transformed_features[mask, 0],
                np.zeros(mask.sum()),
                label=name,
                alpha=0.75,
                s=36,
            )

    if query_point is not None:
        qp = np.asarray(query_point).ravel()
        qx = qp[0]
        qy = qp[1] if len(qp) >= 2 and n_dims >= 2 else 0.0
        ax.scatter([qx], [qy], c="black", marker="*", s=220, label="Query Image", zorder=5)

    ax.set_xlabel("LD1")
    ax.set_ylabel("LD2" if n_dims >= 2 else "Axis")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    if len(unique_labels) <= 12:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig
