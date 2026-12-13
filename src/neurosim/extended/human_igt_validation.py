"""Study 7: Real Human Empirical Validation on Steingroever et al. (2015) Many-Labs IGT (N=504)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, wilcoxon

from neurosim.phenotypes import set_global_seed


def load_steingroever_igt_100(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load N=504 human 100-trial IGT datasets (choices 0..3, wins >=0, losses >=0, study IDs)."""
    c_df = pd.read_csv(data_dir / "choice_100.csv")
    w_df = pd.read_csv(data_dir / "wi_100.csv")
    l_df = pd.read_csv(data_dir / "lo_100.csv")
    idx_df = pd.read_csv(data_dir / "index_100.csv")

    choices = c_df.to_numpy(dtype=np.int64) - 1  # Decks A..D -> 0..3
    wins = w_df.to_numpy(dtype=np.float64) / 100.0
    losses = np.abs(l_df.to_numpy(dtype=np.float64)) / 100.0
    studies = idx_df["Study"].astype(str).to_numpy()

    assert choices.shape == wins.shape == losses.shape
    assert choices.shape[1] == 100
    assert int(choices.min()) >= 0 and int(choices.max()) <= 3
    return choices, wins, losses, studies


def _eval_sym_q_trajectory(
    params: np.ndarray,
    c: np.ndarray,
    w: np.ndarray,
    l: np.ndarray,
    start_eval: int = 0,
    end_eval: int = 100,
) -> tuple[float, float]:
    """Exact log-likelihood and 1-step accuracy for 2-param Symmetric Q-Learning."""
    alpha = float(params[0])
    beta = float(params[1])
    q0 = q1 = q2 = q3 = 0.0
    q = [0.0, 0.0, 0.0, 0.0]
    nll = 0.0
    correct = 0

    for t in range(end_eval):
        # Softmax with log-sum-exp stability
        b0 = beta * q[0]
        b1 = beta * q[1]
        b2 = beta * q[2]
        b3 = beta * q[3]
        mx = max(b0, b1, b2, b3)
        e0 = math.exp(b0 - mx)
        e1 = math.exp(b1 - mx)
        e2 = math.exp(b2 - mx)
        e3 = math.exp(b3 - mx)
        z = e0 + e1 + e2 + e3
        log_z = mx + math.log(z)

        act = int(c[t])
        if t >= start_eval:
            lp = (beta * q[act]) - log_z
            nll -= lp
            # Argmax tie-break uses first maximum
            best = 0
            best_v = q[0]
            if q[1] > best_v:
                best, best_v = 1, q[1]
            if q[2] > best_v:
                best, best_v = 2, q[2]
            if q[3] > best_v:
                best = 3
            if act == best:
                correct += 1

        r = float(w[t] - l[t])
        q[act] += alpha * (r - q[act])

    return nll, correct / max(1, end_eval - start_eval)


def _eval_neurosim_trajectory(
    params: np.ndarray,
    c: np.ndarray,
    w: np.ndarray,
    l: np.ndarray,
    start_eval: int = 0,
    end_eval: int = 100,
) -> tuple[float, float]:
    """Exact log-likelihood and 1-step accuracy for 5-param neurosim Asymmetric RL."""
    rho_neg = float(params[0])
    alpha_pos = float(params[1])
    alpha_neg = float(params[2])
    wm_leak = float(params[3])
    beta = float(params[4])

    q = [0.0, 0.0, 0.0, 0.0]
    keep = 1.0 - wm_leak
    nll = 0.0
    correct = 0

    for t in range(end_eval):
        b0 = beta * q[0]
        b1 = beta * q[1]
        b2 = beta * q[2]
        b3 = beta * q[3]
        mx = max(b0, b1, b2, b3)
        z = math.exp(b0 - mx) + math.exp(b1 - mx) + math.exp(b2 - mx) + math.exp(b3 - mx)
        log_z = mx + math.log(z)

        act = int(c[t])
        if t >= start_eval:
            lp = (beta * q[act]) - log_z
            nll -= lp
            best = 0
            best_v = q[0]
            if q[1] > best_v:
                best, best_v = 1, q[1]
            if q[2] > best_v:
                best, best_v = 2, q[2]
            if q[3] > best_v:
                best = 3
            if act == best:
                correct += 1

        r_subj = float(w[t]) - rho_neg * float(l[t])
        rpe = r_subj - q[act]
        lr = alpha_pos if rpe >= 0.0 else alpha_neg
        # Leaky working-memory decay on unchosen deck values
        for j in range(4):
            if j != act:
                q[j] *= keep
        q[act] += lr * rpe

    return nll, correct / max(1, end_eval - start_eval)


def _fit_sym_q(c: np.ndarray, w: np.ndarray, l: np.ndarray, end_fit: int) -> tuple[np.ndarray, float]:
    starts = (
        np.array([0.10, 1.5]),
        np.array([0.35, 3.0]),
        np.array([0.65, 0.8]),
        np.array([0.20, 5.0]),
    )
    bounds = ((0.005, 0.95), (0.10, 8.0))
    best_x = starts[0]
    best_nll = float("inf")
    for x0 in starts:
        res = minimize(
            lambda p: _eval_sym_q_trajectory(p, c, w, l, 0, end_fit)[0],
            x0,
            method="L-BFGS-B",
            bounds=bounds,
        )
        if float(res.fun) < best_nll:
            best_nll = float(res.fun)
            best_x = np.asarray(res.x, dtype=np.float64)
    return best_x, best_nll


def _fit_neurosim(c: np.ndarray, w: np.ndarray, l: np.ndarray, end_fit: int) -> tuple[np.ndarray, float]:
    # params: [rho_neg, alpha_pos, alpha_neg, wm_leak, beta] bounded to PhenotypeConfig physiological range
    starts = (
        np.array([1.0, 0.25, 0.25, 0.05, 2.0]),
        np.array([2.2, 0.45, 0.12, 0.14, 3.5]),
        np.array([0.5, 0.15, 0.35, 0.02, 1.2]),
        np.array([1.5, 0.65, 0.08, 0.20, 5.0]),
    )
    bounds = (
        (0.20, 4.0),
        (0.01, 0.90),
        (0.01, 0.90),
        (0.0, 0.25),
        (0.10, 8.0),
    )
    best_x = starts[0]
    best_nll = float("inf")
    for x0 in starts:
        res = minimize(
            lambda p: _eval_neurosim_trajectory(p, c, w, l, 0, end_fit)[0],
            x0,
            method="L-BFGS-B",
            bounds=bounds,
        )
        if float(res.fun) < best_nll:
            best_nll = float(res.fun)
            best_x = np.asarray(res.x, dtype=np.float64)
    return best_x, best_nll


def fit_human_igt_cohort(
    choices: np.ndarray,
    wins: np.ndarray,
    losses: np.ndarray,
    studies: np.ndarray,
) -> pd.DataFrame:
    """Fit Null, Symmetric Q-Learning, and neurosim Asymmetric RL across N subjects."""
    n_subj, n_trials = choices.shape
    assert n_trials == 100
    null_nll_full = float(-100.0 * math.log(0.25))
    null_nll_holdout = float(-20.0 * math.log(0.25))
    log_100 = math.log(100.0)

    rows: list[dict[str, object]] = []
    for i in range(n_subj):
        c, w, l = choices[i], wins[i], losses[i]

        # Empirical behavioral metrics
        good_all = int(np.sum((c == 2) | (c == 3)))
        bad_all = 100 - good_all
        net_score = float(good_all - bad_all)
        adv_rate = float(good_all / 100.0)
        deck_rates = [float(np.mean(c == d)) for d in range(4)]

        # Full 100-trial MLE + BIC
        sym_p, sym_nll = _fit_sym_q(c, w, l, end_fit=100)
        sym_bic = 2.0 * sym_nll + 2.0 * log_100
        _, sym_acc = _eval_sym_q_trajectory(sym_p, c, w, l, start_eval=0, end_eval=100)

        ns_p, ns_nll = _fit_neurosim(c, w, l, end_fit=100)
        ns_bic = 2.0 * ns_nll + 5.0 * log_100
        _, ns_acc = _eval_neurosim_trajectory(ns_p, c, w, l, start_eval=0, end_eval=100)

        null_bic = 2.0 * null_nll_full

        # Strict out-of-sample temporal validation (Fit 1..80 -> Predict 81..100)
        sym_p80, _ = _fit_sym_q(c, w, l, end_fit=80)
        sym_hold_nll, sym_hold_acc = _eval_sym_q_trajectory(sym_p80, c, w, l, start_eval=80, end_eval=100)

        ns_p80, _ = _fit_neurosim(c, w, l, end_fit=80)
        ns_hold_nll, ns_hold_acc = _eval_neurosim_trajectory(ns_p80, c, w, l, start_eval=80, end_eval=100)

        rows.append(
            {
                "subject_idx": i,
                "study": str(studies[i]),
                "igt_net_score": net_score,
                "igt_advantageous_rate": adv_rate,
                "deck_a_rate": deck_rates[0],
                "deck_b_rate": deck_rates[1],
                "deck_c_rate": deck_rates[2],
                "deck_d_rate": deck_rates[3],
                "null_nll": null_nll_full,
                "null_bic": null_bic,
                "null_holdout_nll": null_nll_holdout,
                "sym_nll": sym_nll,
                "sym_bic": sym_bic,
                "sym_acc": sym_acc,
                "sym_holdout_nll": sym_hold_nll,
                "sym_holdout_acc": sym_hold_acc,
                "neurosim_nll": ns_nll,
                "neurosim_bic": ns_bic,
                "neurosim_acc": ns_acc,
                "neurosim_holdout_nll": ns_hold_nll,
                "neurosim_holdout_acc": ns_hold_acc,
                "rho_neg": float(ns_p[0]),
                "log10_rho_neg": float(np.log10(max(1e-4, ns_p[0]))),
                "alpha_pos": float(ns_p[1]),
                "alpha_neg": float(ns_p[2]),
                "rpe_asym": float(ns_p[1] - ns_p[2]),
                "wm_leak": float(ns_p[3]),
                "beta": float(ns_p[4]),
                "rho_neg_80": float(ns_p80[0]),
                "alpha_pos_80": float(ns_p80[1]),
                "alpha_neg_80": float(ns_p80[2]),
                "wm_leak_80": float(ns_p80[3]),
                "beta_80": float(ns_p80[4]),
            }
        )

    return pd.DataFrame(rows)


def run_ppc_replay(
    subjects_df: pd.DataFrame,
    choices_human: np.ndarray,
    wins_human: np.ndarray,
    losses_human: np.ndarray,
    n_repeats: int = 5,
    seed: int = 91000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Conditional 1-Step-Ahead Posterior Predictive Check using Trials 1-80 fits."""
    _ = (n_repeats, seed)
    n_subj = len(subjects_df)
    ppc_adv = np.zeros((n_subj, 5), dtype=np.float64)
    ppc_decks = np.zeros((n_subj, 4), dtype=np.float64)

    for i in range(n_subj):
        row = subjects_df.iloc[i]
        rho_neg = float(row["rho_neg_80"])
        a_pos = float(row["alpha_pos_80"])
        a_neg = float(row["alpha_neg_80"])
        keep = 1.0 - float(row["wm_leak_80"])
        beta = float(row["beta_80"])

        q = np.zeros(4, dtype=np.float64)
        pi_traj = np.zeros((100, 4), dtype=np.float64)
        c_i, w_i, l_i = choices_human[i], wins_human[i], losses_human[i]

        for t in range(100):
            lg = beta * q
            lg -= np.max(lg)
            pi = np.exp(lg)
            pi /= np.sum(pi)
            pi_traj[t] = pi

            act = int(c_i[t])
            r_subj = float(w_i[t]) - rho_neg * float(l_i[t])
            rpe = r_subj - q[act]
            lr = a_pos if rpe >= 0.0 else a_neg
            for j in range(4):
                if j != act:
                    q[j] *= keep
            q[act] += lr * rpe

        for b in range(5):
            blk_pi = pi_traj[b * 20 : (b + 1) * 20]
            ppc_adv[i, b] = float(np.mean(blk_pi[:, 2] + blk_pi[:, 3]))
        ppc_decks[i] = pi_traj.mean(axis=0)

    ppc_adv_subj = ppc_adv
    ppc_decks_subj = ppc_decks

    block_rows = []
    for b in range(5):
        h_blk = np.mean((choices_human[:, b * 20 : (b + 1) * 20] == 2) | (choices_human[:, b * 20 : (b + 1) * 20] == 3), axis=1)
        p_blk = ppc_adv_subj[:, b]
        block_rows.append(
            {
                "block": b + 1,
                "trials_label": f"{b * 20 + 1}-{(b + 1) * 20}",
                "human_adv_mean": float(np.mean(h_blk)),
                "human_adv_ci95": float(np.std(h_blk) / np.sqrt(n_subj) * 1.96),
                "ppc_adv_mean": float(np.mean(p_blk)),
                "ppc_adv_ci95": float(np.std(p_blk) / np.sqrt(n_subj) * 1.96),
            }
        )

    deck_names = ("Deck A\n(Bad Freq.)", "Deck B\n(Bad Rare)", "Deck C\n(Good Freq.)", "Deck D\n(Good Rare)")
    deck_cols = ("deck_a_rate", "deck_b_rate", "deck_c_rate", "deck_d_rate")
    deck_rows = []
    for d in range(4):
        h_d = subjects_df[deck_cols[d]].to_numpy()
        p_d = ppc_decks_subj[:, d]
        deck_rows.append(
            {
                "deck": d,
                "deck_label": deck_names[d],
                "human_rate_mean": float(np.mean(h_d)),
                "human_rate_ci95": float(np.std(h_d) / np.sqrt(n_subj) * 1.96),
                "ppc_rate_mean": float(np.mean(p_d)),
                "ppc_rate_ci95": float(np.std(p_d) / np.sqrt(n_subj) * 1.96),
            }
        )

    return pd.DataFrame(block_rows), pd.DataFrame(deck_rows)


def run_study7_human_igt(
    data_dir: Path,
    max_subjects: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run full Study 7 human IGT validation pipeline and return dataframes + summary metrics."""
    choices, wins, losses, studies = load_steingroever_igt_100(data_dir)
    if max_subjects is not None:
        choices = choices[:max_subjects]
        wins = wins[:max_subjects]
        losses = losses[:max_subjects]
        studies = studies[:max_subjects]

    subjects_df = fit_human_igt_cohort(choices, wins, losses, studies)
    block_ppc_df, deck_ppc_df = run_ppc_replay(subjects_df, choices, wins, losses)

    n_subj = len(subjects_df)
    r_rho_net, p_rho_net = pearsonr(subjects_df["log10_rho_neg"], subjects_df["igt_net_score"])
    r_leak_net, p_leak_net = pearsonr(subjects_df["wm_leak"], subjects_df["igt_net_score"])
    r_asym_net, p_asym_net = pearsonr(subjects_df["rpe_asym"], subjects_df["igt_net_score"])
    r_beta_net, p_beta_net = pearsonr(subjects_df["beta"], subjects_df["igt_net_score"])
    r_ppc_blk, _ = pearsonr(block_ppc_df["human_adv_mean"], block_ppc_df["ppc_adv_mean"])

    _, p_holdout_vs_sym = wilcoxon(subjects_df["neurosim_holdout_nll"], subjects_df["sym_holdout_nll"], alternative="less")
    _, p_holdout_vs_null = wilcoxon(subjects_df["neurosim_holdout_nll"], subjects_df["null_holdout_nll"], alternative="less")

    bic_winner_neurosim = float(
        np.mean((subjects_df["neurosim_bic"] < subjects_df["sym_bic"]) & (subjects_df["neurosim_bic"] < subjects_df["null_bic"]))
    )
    bic_beats_null = float(np.mean(subjects_df["neurosim_bic"] < subjects_df["null_bic"]))
    holdout_beats_sym = float(np.mean(subjects_df["neurosim_holdout_nll"] < subjects_df["sym_holdout_nll"]))
    holdout_beats_null = float(np.mean(subjects_df["neurosim_holdout_nll"] < subjects_df["null_holdout_nll"]))

    summary: dict[str, object] = {
        "n_subjects": n_subj,
        "total_trials": int(n_subj * 100),
        "human_net_score_mean": round(float(subjects_df["igt_net_score"].mean()), 3),
        "human_net_score_sd": round(float(subjects_df["igt_net_score"].std()), 3),
        "human_adv_rate_mean": round(float(subjects_df["igt_advantageous_rate"].mean()), 4),
        "models": {
            "null": {
                "bic_mean": round(float(subjects_df["null_bic"].mean()), 2),
                "holdout_nll_mean": round(float(subjects_df["null_holdout_nll"].mean()), 2),
                "holdout_acc_mean": 0.25,
            },
            "symmetric_q": {
                "nll_mean": round(float(subjects_df["sym_nll"].mean()), 2),
                "bic_mean": round(float(subjects_df["sym_bic"].mean()), 2),
                "acc_mean": round(float(subjects_df["sym_acc"].mean()), 4),
                "holdout_nll_mean": round(float(subjects_df["sym_holdout_nll"].mean()), 2),
                "holdout_acc_mean": round(float(subjects_df["sym_holdout_acc"].mean()), 4),
            },
            "neurosim_asymmetric": {
                "nll_mean": round(float(subjects_df["neurosim_nll"].mean()), 2),
                "bic_mean": round(float(subjects_df["neurosim_bic"].mean()), 2),
                "acc_mean": round(float(subjects_df["neurosim_acc"].mean()), 4),
                "holdout_nll_mean": round(float(subjects_df["neurosim_holdout_nll"].mean()), 2),
                "holdout_acc_mean": round(float(subjects_df["neurosim_holdout_acc"].mean()), 4),
            },
        },
        "model_selection": {
            "delta_bic_vs_null": round(float((subjects_df["null_bic"] - subjects_df["neurosim_bic"]).mean()), 2),
            "delta_bic_vs_sym": round(float((subjects_df["sym_bic"] - subjects_df["neurosim_bic"]).mean()), 2),
            "bic_neurosim_best_frac": round(bic_winner_neurosim, 4),
            "bic_neurosim_beats_null_frac": round(bic_beats_null, 4),
            "holdout_neurosim_beats_sym_frac": round(holdout_beats_sym, 4),
            "holdout_neurosim_beats_null_frac": round(holdout_beats_null, 4),
            "wilcoxon_p_holdout_vs_sym": float(p_holdout_vs_sym),
            "wilcoxon_p_holdout_vs_null": float(p_holdout_vs_null),
        },
        "fitted_params_median": {
            "rho_neg": round(float(subjects_df["rho_neg"].median()), 3),
            "alpha_pos": round(float(subjects_df["alpha_pos"].median()), 3),
            "alpha_neg": round(float(subjects_df["alpha_neg"].median()), 3),
            "wm_leak": round(float(subjects_df["wm_leak"].median()), 3),
            "beta": round(float(subjects_df["beta"].median()), 3),
        },
        "correlations_with_igt_net_score": {
            "log10_rho_neg": {"r": round(float(r_rho_net), 4), "p": float(p_rho_net)},
            "wm_leak": {"r": round(float(r_leak_net), 4), "p": float(p_leak_net)},
            "rpe_asym": {"r": round(float(r_asym_net), 4), "p": float(p_asym_net)},
            "beta": {"r": round(float(r_beta_net), 4), "p": float(p_beta_net)},
        },
        "ppc_block_correlation_r": round(float(r_ppc_blk), 4),
        "ppc_blocks": block_ppc_df.round(4).to_dict(orient="records"),
        "ppc_decks": deck_ppc_df.round(4).to_dict(orient="records"),
    }
    return subjects_df, block_ppc_df, deck_ppc_df, summary
