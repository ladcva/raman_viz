#!/usr/bin/env python3
import os
from typing import Tuple, List, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

DATASETS = [
    ("acid", "./data/acid.csv"),
    ("pthiol", "./data/pthiol.csv"),
    ("amino", "./data/amino.csv"),
    ("3m1p", "./data/3m1p.csv"),
]

OUTPUT_PDF = "viz.pdf"

COLOR_MAP = {0: "blue", 1: "red"}
LABEL_NAMES = {0: "Class 0", 1: "Class 1"}


def cohen_d(group0: np.ndarray, group1: np.ndarray) -> float:
    g0 = np.asarray(group0)
    g1 = np.asarray(group1)
    n0, n1 = len(g0), len(g1)
    if n0 < 2 or n1 < 2:
        return np.nan
    var0 = g0.var(ddof=1)
    var1 = g1.var(ddof=1)
    pooled_var = ((n0 - 1) * var0 + (n1 - 1) * var1) / (n0 + n1 - 2)
    if pooled_var <= 0:
        return np.nan
    return (g1.mean() - g0.mean()) / np.sqrt(pooled_var)


def get_feature_axis(features: pd.DataFrame) -> np.ndarray:
    try:
        return features.columns.astype(float).values
    except Exception:
        return np.arange(features.shape[1])


def add_dataset_overview_page(
    name: str, X: pd.DataFrame, y: pd.Series, pdf: PdfPages
) -> None:
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")

    n_samples, n_features = X.shape
    class_counts = y.value_counts().sort_index()

    lines = [
        f"Dataset: {name}",
        "",
        f"Number of samples: {n_samples}",
        f"Number of features: {n_features}",
        "",
        "Class distribution:",
    ]
    for cls, cnt in class_counts.items():
        lines.append(f"  - Label {cls}: {cnt} samples")

    lines.append("")
    lines.append("Feature statistics (first 10 features):")
    desc = X.iloc[:, : min(10, n_features)].describe().T

    text = "\n".join(lines)
    ax.text(
        0.01,
        0.99,
        text,
        va="top",
        ha="left",
        fontsize=10,
        family="monospace",
    )

    table_y = 0.55
    ax.text(
        0.01,
        table_y,
        desc.to_string(float_format=lambda v: f"{v:8.3f}"),
        va="top",
        ha="left",
        fontsize=8,
        family="monospace",
    )

    fig.suptitle(f"{name} – Dataset Overview", fontsize=14, y=0.97)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_mean_spectra(name: str, X: pd.DataFrame, y: pd.Series, pdf: PdfPages) -> None:
    x_axis = get_feature_axis(X)
    fig, ax = plt.subplots(figsize=(8, 5))

    for cls in sorted(y.unique()):
        mask = y == cls
        if mask.sum() < 2:
            continue
        mean_spec = X[mask].mean(axis=0).values
        std_spec = X[mask].std(axis=0).values

        color = COLOR_MAP.get(int(cls), None)
        label = LABEL_NAMES.get(int(cls), f"Class {cls}")

        ax.plot(x_axis, mean_spec, color=color, label=f"{label} mean")
        ax.fill_between(
            x_axis,
            mean_spec - std_spec,
            mean_spec + std_spec,
            color=color,
            alpha=0.15,
        )

    ax.set_xlabel("Raman Shift (arb. units or feature index)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title(f"{name} – Mean Spectrum by Class")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_difference_spectrum(
    name: str, X: pd.DataFrame, y: pd.Series, pdf: PdfPages
) -> None:
    classes = sorted(y.unique())
    if not (0 in classes and 1 in classes):
        return

    x_axis = get_feature_axis(X)
    mean0 = X[y == 0].mean(axis=0).values
    mean1 = X[y == 1].mean(axis=0).values
    diff = mean1 - mean0

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x_axis, diff, color="black", lw=1)
    ax.axhline(0, color="gray", lw=0.8, linestyle="--")

    ax.set_xlabel("Raman Shift")
    ax.set_ylabel("Mean(1) - Mean(0)")
    ax.set_title(f"{name} – Difference Spectrum (Class 1 minus Class 0)")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_explained_variance(name: str, pca: PCA, pdf: PdfPages) -> None:
    evr = pca.explained_variance_ratio_
    idx = np.arange(1, len(evr) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(idx, evr, alpha=0.7)
    ax.plot(idx, np.cumsum(evr), marker="o")

    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title(f"{name} – PCA Explained Variance")
    ax.set_xticks(idx)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_pca_scatter(
    name: str,
    X_pca: np.ndarray,
    y: pd.Series,
    pca: PCA,
    dims: Tuple[int, int],
    pdf: PdfPages,
) -> None:
    i, j = dims
    fig, ax = plt.subplots(figsize=(6, 5))

    for cls in sorted(y.unique()):
        mask = (y == cls).values
        color = COLOR_MAP.get(int(cls), None)
        label = LABEL_NAMES.get(int(cls), f"Class {cls}")
        ax.scatter(
            X_pca[mask, i],
            X_pca[mask, j],
            s=25,
            alpha=0.7,
            color=color,
            label=label,
            edgecolor="k",
            linewidth=0.3,
        )

    ax.set_xlabel(f"PC{i+1} ({pca.explained_variance_ratio_[i]*100:.1f}% var)")
    ax.set_ylabel(f"PC{j+1} ({pca.explained_variance_ratio_[j]*100:.1f}% var)")
    ax.set_title(f"{name} – PCA Scatter (PC{i+1} vs PC{j+1})")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_pca_boxplots(
    name: str, X_pca: np.ndarray, y: pd.Series, n_components_box: int, pdf: PdfPages
) -> None:
    unique_classes = sorted(y.unique())
    if len(unique_classes) < 2:
        return

    n_components_box = min(n_components_box, X_pca.shape[1], 3)

    fig, axes = plt.subplots(
        1, n_components_box, figsize=(5 * n_components_box, 4), squeeze=False
    )
    axes = axes[0]

    for k in range(n_components_box):
        ax = axes[k]
        data = []
        labels = []
        for cls in unique_classes:
            mask = (y == cls).values
            data.append(X_pca[mask, k])
            labels.append(f"{cls}")

        ax.boxplot(data, labels=labels)
        ax.set_title(f"PC{k+1} Scores by Label")
        ax.set_xlabel("Label")
        ax.set_ylabel("PC score")
        ax.grid(alpha=0.3)

    fig.suptitle(f"{name} – PCA Score Distribution by Class", fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def plot_lda_projection(
    name: str, X_lda: np.ndarray, y: pd.Series, pdf: PdfPages
) -> None:
    unique_classes = sorted(y.unique())
    n_comp = X_lda.shape[1]

    if n_comp == 1:
        fig, ax = plt.subplots(figsize=(7, 4))
        for cls in unique_classes:
            mask = (y == cls).values
            color = COLOR_MAP.get(int(cls), None)
            label = LABEL_NAMES.get(int(cls), f"Class {cls}")
            ax.hist(
                X_lda[mask, 0],
                bins=30,
                density=True,
                alpha=0.5,
                color=color,
                label=label,
            )

        ax.set_xlabel("LDA Component 1")
        ax.set_ylabel("Density")
        ax.set_title(f"{name} – LDA 1D Projection (Histogram by Class)")
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        fig, ax = plt.subplots(figsize=(6, 5))
        for cls in unique_classes:
            mask = (y == cls).values
            color = COLOR_MAP.get(int(cls), None)
            label = LABEL_NAMES.get(int(cls), f"Class {cls}")
            ax.scatter(
                X_lda[mask, 0],
                X_lda[mask, 1],
                s=25,
                alpha=0.7,
                color=color,
                label=label,
                edgecolor="k",
                linewidth=0.3,
            )

        ax.set_xlabel("LDA 1")
        ax.set_ylabel("LDA 2")
        ax.set_title(f"{name} – LDA 2D Projection")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def compute_separation_metrics(
    X_scaled: np.ndarray, y: pd.Series, X_pca: np.ndarray, pca: PCA
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {
        "pc1_d": None,
        "pc2_d": None,
        "pca_var": pca.explained_variance_ratio_[:5],
        "lda_cv_mean": None,
        "lda_cv_std": None,
        "lda_error": None,
        "logreg_cv_mean": None,
        "logreg_cv_std": None,
        "logreg_error": None,
    }

    unique_labels = np.unique(y)
    if len(unique_labels) == 2 and X_pca.shape[1] >= 1:
        mask0 = (y == 0).values
        mask1 = (y == 1).values
        metrics["pc1_d"] = cohen_d(X_pca[mask0, 0], X_pca[mask1, 0])
        if X_pca.shape[1] >= 2:
            metrics["pc2_d"] = cohen_d(X_pca[mask0, 1], X_pca[mask1, 1])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    try:
        lda_clf = LinearDiscriminantAnalysis()
        lda_scores = cross_val_score(lda_clf, X_scaled, y, cv=cv, scoring="accuracy")
        metrics["lda_cv_mean"] = float(lda_scores.mean())
        metrics["lda_cv_std"] = float(lda_scores.std())
    except Exception as e:
        metrics["lda_error"] = str(e)

    try:
        log_reg = LogisticRegression(max_iter=500, n_jobs=-1)
        log_scores = cross_val_score(log_reg, X_scaled, y, cv=cv, scoring="accuracy")
        metrics["logreg_cv_mean"] = float(log_scores.mean())
        metrics["logreg_cv_std"] = float(log_scores.std())
    except Exception as e:
        metrics["logreg_error"] = str(e)

    return metrics


def add_separation_metrics_page(
    name: str,
    metrics: Dict[str, Any],
    pdf: PdfPages,
) -> None:
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")

    lines: List[str] = [f"{name} – Quantitative Separation Summary", ""]

    pc1_d = metrics.get("pc1_d")
    pc2_d = metrics.get("pc2_d")
    if pc1_d is not None and not np.isnan(pc1_d):
        lines.append(f"Cohen's d on PC1 (1 vs 0): {pc1_d: .3f}")
    if pc2_d is not None and not np.isnan(pc2_d):
        lines.append(f"Cohen's d on PC2 (1 vs 0): {pc2_d: .3f}")
    if pc1_d is None and pc2_d is None:
        lines.append("Cohen's d not computed (requires exactly 2 classes and PCA).")

    lines.append("")
    lines.append("PCA variance (first 5 components):")
    pca_var = metrics.get("pca_var", [])
    for i, var in enumerate(pca_var, start=1):
        lines.append(f"  PC{i}: {var*100:5.2f}%")

    lda_mean = metrics.get("lda_cv_mean")
    lda_std = metrics.get("lda_cv_std")
    lda_error = metrics.get("lda_error")
    lines.append("")
    if lda_mean is not None:
        lines.append(
            f"LDA CV accuracy (5-fold, on scaled features): "
            f"{lda_mean:.3f} ± {lda_std:.3f}"
        )
    elif lda_error:
        lines.append(f"LDA CV failed: {lda_error}")

    log_mean = metrics.get("logreg_cv_mean")
    log_std = metrics.get("logreg_cv_std")
    log_error = metrics.get("logreg_error")
    if log_mean is not None:
        lines.append(
            f"Logistic Regression CV accuracy (5-fold, on scaled features): "
            f"{log_mean:.3f} ± {log_std:.3f}"
        )
    elif log_error:
        lines.append(f"Logistic Regression CV failed: {log_error}")

    text = "\n".join(lines)
    ax.text(
        0.01,
        0.99,
        text,
        va="top",
        ha="left",
        fontsize=10,
        family="monospace",
    )

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def add_dataset_comparison_page(
    summaries: List[Dict[str, Any]], pdf: PdfPages
) -> None:
    if not summaries:
        return

    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")

    lines: List[str] = ["Raman Datasets – Comparison Summary", ""]

    for s in summaries:
        name = s.get("name", "?")
        n_samples = s.get("n_samples", "?")
        n_features = s.get("n_features", "?")
        class_counts = s.get("class_counts", {})

        lines.append(f"Dataset: {name}")
        lines.append(f"  Samples: {n_samples}, Features: {n_features}")

        if class_counts:
            cc_str = ", ".join(f"{int(k)}={v}" for k, v in class_counts.items())
            lines.append(f"  Class counts: {cc_str}")

        pc1_d = s.get("pc1_d")
        pc2_d = s.get("pc2_d")
        if pc1_d is not None and not np.isnan(pc1_d):
            lines.append(f"  Cohen's d PC1 (1 vs 0): {pc1_d: .3f}")
        if pc2_d is not None and not np.isnan(pc2_d):
            lines.append(f"  Cohen's d PC2 (1 vs 0): {pc2_d: .3f}")

        lda_mean = s.get("lda_cv_mean")
        lda_std = s.get("lda_cv_std")
        lda_error = s.get("lda_error")
        if lda_mean is not None:
            lines.append(
                f"  LDA CV accuracy: {lda_mean:.3f} ± {lda_std:.3f}"
            )
        elif lda_error:
            lines.append(f"  LDA CV failed: {lda_error}")

        log_mean = s.get("logreg_cv_mean")
        log_std = s.get("logreg_cv_std")
        log_error = s.get("logreg_error")
        if log_mean is not None:
            lines.append(
                f"  Logistic Regression CV: {log_mean:.3f} ± {log_std:.3f}"
            )
        elif log_error:
            lines.append(f"  Logistic Regression CV failed: {log_error}")

        lines.append("")

    text = "\n".join(lines)
    ax.text(
        0.01,
        0.99,
        text,
        va="top",
        ha="left",
        fontsize=10,
        family="monospace",
    )

    fig.suptitle("Dataset Comparison Summary", fontsize=14, y=0.97)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def analyze_dataset(name: str, path: str, pdf: PdfPages) -> Dict[str, Any] | None:
    print(f"Processing dataset: {name} ({path})")

    if not os.path.exists(path):
        print("  -> File not found, skipping.")
        return None

    df = pd.read_csv(path)
    if df.shape[1] < 2:
        print("  -> Not enough columns, skipping.")
        return None

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1].astype(int)

    add_dataset_overview_page(name, X, y, pdf)
    plot_mean_spectra(name, X, y, pdf)
    plot_difference_spectrum(name, X, y, pdf)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_components = min(10, X.shape[0], X.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    plot_explained_variance(name, pca, pdf)
    plot_pca_scatter(name, X_pca, y, pca, dims=(0, 1), pdf=pdf)
    if X_pca.shape[1] >= 3:
        plot_pca_scatter(name, X_pca, y, pca, dims=(0, 2), pdf=pdf)

    plot_pca_boxplots(name, X_pca, y, n_components_box=3, pdf=pdf)

    X_lda = None
    if y.nunique() > 1:
        lda_components = min(y.nunique() - 1, 2)
        lda = LinearDiscriminantAnalysis(n_components=lda_components)
        X_lda = lda.fit_transform(X_scaled, y)
        plot_lda_projection(name, X_lda, y, pdf)

    metrics = compute_separation_metrics(X_scaled, y, X_pca, pca)
    add_separation_metrics_page(name, metrics, pdf)

    class_counts = y.value_counts().sort_index().to_dict()
    summary: Dict[str, Any] = {
        "name": name,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "class_counts": class_counts,
        **metrics,
    }
    return summary


def main():
    os.makedirs(os.path.dirname(OUTPUT_PDF) or ".", exist_ok=True)

    with PdfPages(OUTPUT_PDF) as pdf:
        summaries: List[Dict[str, Any]] = []
        for name, path in DATASETS:
            summary = analyze_dataset(name, path, pdf)
            if summary is not None:
                summaries.append(summary)

        if summaries:
            add_dataset_comparison_page(summaries, pdf)

    print(f"Report saved to: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
