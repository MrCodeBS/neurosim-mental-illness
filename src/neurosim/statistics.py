"""Statistical testing, dimensionality reduction, classification, and LaTeX table export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from neurosim.phenotypes import DISORDER_NAMES, PHENOTYPE_ORDER, PHENOTYPES


def _cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return 0.0
    vx = float(np.var(x, ddof=1))
    vy = float(np.var(y, ddof=1))
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / max(1, nx + ny - 2))
    if pooled < 1e-12:
        return 0.0
    return float((np.mean(x) - np.mean(y)) / pooled)


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda t: t[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def compute_group_comparisons(
    df: pd.DataFrame,
    metric_cols: list[str],
    control_name: str = "control",
) -> pd.DataFrame:
    """Compute Mean±SD, Welch t-test, Holm-Bonferroni p_adj, and Cohen's d vs. control."""
    rows = []
    ctrl_df = df[df["phenotype"] == control_name]

    # Collect raw rows first, then apply Holm-Bonferroni across all disorder comparisons per metric
    for metric in metric_cols:
        ctrl_vals = ctrl_df[metric].dropna().to_numpy(dtype=np.float64)
        rows.append(
            {
                "metric": metric,
                "phenotype": control_name,
                "label": PHENOTYPES[control_name].label,
                "mean": float(np.mean(ctrl_vals)),
                "sd": float(np.std(ctrl_vals, ddof=1)) if len(ctrl_vals) > 1 else 0.0,
                "t_stat": 0.0,
                "p_raw": 1.0,
                "p_adj": 1.0,
                "cohens_d": 0.0,
            }
        )

        raw_p_list: list[float] = []
        temp_rows = []
        for dis in DISORDER_NAMES:
            dis_vals = df[df["phenotype"] == dis][metric].dropna().to_numpy(dtype=np.float64)
            t_stat, p_val = ttest_ind(dis_vals, ctrl_vals, equal_var=False)
            if np.isnan(t_stat):
                t_stat, p_val = 0.0, 1.0
            d_val = _cohens_d(dis_vals, ctrl_vals)
            raw_p_list.append(float(p_val))
            temp_rows.append(
                {
                    "metric": metric,
                    "phenotype": dis,
                    "label": PHENOTYPES[dis].label,
                    "mean": float(np.mean(dis_vals)),
                    "sd": float(np.std(dis_vals, ddof=1)) if len(dis_vals) > 1 else 0.0,
                    "t_stat": float(t_stat),
                    "p_raw": float(p_val),
                    "cohens_d": float(d_val),
                }
            )

        p_adj_list = _holm_bonferroni(raw_p_list)
        for r, p_adj in zip(temp_rows, p_adj_list):
            r["p_adj"] = float(p_adj)
            rows.append(r)

    return pd.DataFrame(rows)


def compute_phenotype_separability(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_folds: int = 5,
    reg: float = 1.0,
) -> dict[str, object]:
    """Run 2D PCA and stratified k-fold Ridge classification on standardized behavioral features."""
    x_raw = df[feature_cols].to_numpy(dtype=np.float64)
    y_labels = df["phenotype"].tolist()
    class_names = [p for p in PHENOTYPE_ORDER if p in set(y_labels)]
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    y = np.array([class_to_idx[lbl] for lbl in y_labels], dtype=np.int64)

    # Standardize
    mu = np.mean(x_raw, axis=0, keepdims=True)
    sigma = np.std(x_raw, axis=0, keepdims=True)
    sigma = np.where(sigma < 1e-8, 1.0, sigma)
    x_std = (x_raw - mu) / sigma

    # PCA via SVD
    u, s, vt = np.linalg.svd(x_std, full_matrices=False)
    var_explained = (s ** 2) / max(1e-12, np.sum(s ** 2))
    pca_coords = x_std @ vt[:2].T

    # Stratified k-fold cross-validated Ridge one-vs-rest classifier
    n_classes = len(class_names)
    min_count = min(int(np.sum(y == i)) for i in range(n_classes))
    k = max(2, min(n_folds, min_count))

    folds = np.zeros(len(y), dtype=np.int64)
    for c in range(n_classes):
        idx_c = np.where(y == c)[0]
        for j, idx in enumerate(idx_c):
            folds[idx] = j % k

    y_pred_all = np.zeros_like(y)
    eye_d = np.eye(x_raw.shape[1], dtype=np.float64)

    for fold in range(k):
        test_mask = folds == fold
        train_mask = ~test_mask

        # Fit standardization inside fold to prevent leakage
        f_mu = np.mean(x_raw[train_mask], axis=0, keepdims=True)
        f_sig = np.std(x_raw[train_mask], axis=0, keepdims=True)
        f_sig = np.where(f_sig < 1e-8, 1.0, f_sig)

        x_tr = (x_raw[train_mask] - f_mu) / f_sig
        x_te = (x_raw[test_mask] - f_mu) / f_sig

        y_onehot = np.zeros((np.sum(train_mask), n_classes), dtype=np.float64)
        y_onehot[np.arange(np.sum(train_mask)), y[train_mask]] = 1.0

        w = np.linalg.solve(x_tr.T @ x_tr + reg * eye_d, x_tr.T @ y_onehot)
        scores = x_te @ w
        y_pred_all[test_mask] = np.argmax(scores, axis=1)

    conf_mat = np.zeros((n_classes, n_classes), dtype=np.int64)
    for yt, yp in zip(y, y_pred_all):
        conf_mat[yt, yp] += 1

    accuracy = float(np.mean(y == y_pred_all))
    f1s = []
    for c in range(n_classes):
        tp = float(conf_mat[c, c])
        fp = float(np.sum(conf_mat[:, c]) - tp)
        fn = float(np.sum(conf_mat[c, :]) - tp)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)

    return {
        "class_names": class_names,
        "cv_folds": int(k),
        "cv_accuracy": accuracy,
        "cv_macro_f1": float(np.mean(f1s)),
        "pca_var_pc1": float(var_explained[0]),
        "pca_var_pc2": float(var_explained[1]),
        "pca_coords": pca_coords,
        "confusion_matrix": conf_mat,
    }


def _sig_stars(p_adj: float) -> str:
    if p_adj < 0.001:
        return "***"
    if p_adj < 0.01:
        return "**"
    if p_adj < 0.05:
        return "*"
    return ""


def export_latex_tables(summary_df: pd.DataFrame, tables_dir: Path) -> None:
    """Export publication-formatted LaTeX booktabs tables directly from empirical summaries."""
    tables_dir.mkdir(parents=True, exist_ok=True)

    task_metrics = [
        ("d_prime", "Go/No-Go $d'$"),
        ("commission_error_rate", "Commission Err."),
        ("rt_variability", "RT SD (ms)"),
        ("optimal_choice_rate", "Bandit Opt. Rate"),
        ("perseverative_error_rate", "Persev. Err."),
        ("auc", "Delay Disc. AUC"),
        ("stroop_interference_cost", "Stroop Cost"),
        ("nback_2_acc", "2-Back Acc."),
    ]
    _write_metric_table(
        summary_df,
        task_metrics,
        tables_dir / "table_tasks.tex",
        caption="Cognitive and clinical task performance across simulated phenotypes (mean $\\pm$ SD; Holm--Bonferroni adjusted vs.\\ Control: $^*p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$).",
        label="tab:cognitive_tasks",
    )

    gw_weight_metrics = [
        ("mean_return", "Gridworld Return"),
        ("goal_rate", "Goal Rate"),
        ("safe_shortcut_rate", "Safe Shortcut"),
        ("threat_hit_rate", "Threat Hits/Ep"),
        ("spectral_radius", "Spectral $\\rho(W_{\\text{rec}})$"),
        ("weight_sparsity", "Weight Sparsity"),
        ("participation_ratio_2back", "Hidden PR (2-Back)"),
    ]
    _write_metric_table(
        summary_df,
        gw_weight_metrics,
        tables_dir / "table_gridworld_weights.tex",
        caption="Reinforcement learning Gridworld strategies and RNN recurrent weight/state geometry across phenotypes (mean $\\pm$ SD; Holm--Bonferroni adjusted vs.\\ Control).",
        label="tab:gridworld_weights",
    )


def _write_metric_table(
    summary_df: pd.DataFrame,
    metric_specs: list[tuple[str, str]],
    out_path: Path,
    caption: str,
    label: str,
) -> None:
    short_labels = {
        "control": "Control",
        "depression": "MDD",
        "adhd": "ADHD",
        "anxiety": "GAD",
        "schizophrenia": "SCZ",
    }
    lookup = {
        (row["metric"], row["phenotype"]): row for _, row in summary_df.iterrows()
    }

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Metric & " + " & ".join(short_labels[p] for p in PHENOTYPE_ORDER) + " \\\\",
        "\\midrule",
    ]

    for metric_key, metric_disp in metric_specs:
        cells = []
        for p in PHENOTYPE_ORDER:
            row = lookup[(metric_key, p)]
            stars = "" if p == "control" else _sig_stars(float(row["p_adj"]))
            star_tex = f"^{{{stars}}}" if stars else ""
            if metric_key == "rt_variability":
                cell = f"${row['mean']:.1f} \\pm {row['sd']:.1f}{star_tex}$"
            else:
                cell = f"${row['mean']:.2f} \\pm {row['sd']:.2f}{star_tex}$"
            cells.append(cell)
        lines.append(f"{metric_disp} & " + " & ".join(cells) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")
