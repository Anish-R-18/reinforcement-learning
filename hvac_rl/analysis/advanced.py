"""
analysis/advanced.py
--------------------
Advanced statistical analysis for HVAC-RL experiment results.

Provides tools for:
- Multi-seed result aggregation and confidence intervals.
- Paired statistical tests (Wilcoxon signed-rank, t-test) between agents.
- Sensitivity analysis over hyperparameter sweeps.
- Correlation analysis between state features and rewards.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from utils.logger import get_logger

logger = get_logger(__name__)


def compute_confidence_interval(
    data: Sequence[float],
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """
    Compute mean and symmetric confidence interval using the t-distribution.

    Parameters
    ----------
    data : Sequence[float]
        Sample data.
    confidence : float
        Confidence level in (0, 1).

    Returns
    -------
    Tuple[float, float, float]
        (mean, lower_bound, upper_bound).
    """
    arr = np.asarray(data, dtype=np.float64)
    n = len(arr)
    if n < 2:
        mean = float(np.mean(arr))
        return mean, mean, mean

    mean = float(np.mean(arr))
    sem = float(stats.sem(arr))
    h = sem * float(stats.t.ppf((1 + confidence) / 2.0, df=n - 1))
    return mean, mean - h, mean + h


def aggregate_multi_seed_results(
    seed_results: Dict[int, List[float]],
) -> pd.DataFrame:
    """
    Aggregate episode rewards across multiple seeds into a summary DataFrame.

    Parameters
    ----------
    seed_results : Dict[int, List[float]]
        Mapping of seed → list of per-episode rewards.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: ['seed', 'mean_reward', 'std_reward',
        'min_reward', 'max_reward', 'ci_lower', 'ci_upper'].
    """
    rows = []
    for seed, rewards in seed_results.items():
        arr = np.asarray(rewards, dtype=np.float64)
        mean, ci_lo, ci_hi = compute_confidence_interval(arr)
        rows.append(
            {
                "seed": seed,
                "mean_reward": mean,
                "std_reward": float(np.std(arr)),
                "min_reward": float(np.min(arr)),
                "max_reward": float(np.max(arr)),
                "ci_lower": ci_lo,
                "ci_upper": ci_hi,
                "n_episodes": len(rewards),
            }
        )
    return pd.DataFrame(rows).set_index("seed")


def wilcoxon_test(
    rewards_a: Sequence[float],
    rewards_b: Sequence[float],
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    Perform a Wilcoxon signed-rank test to compare two paired reward sequences.

    Parameters
    ----------
    rewards_a : Sequence[float]
        Rewards from agent/condition A.
    rewards_b : Sequence[float]
        Rewards from agent/condition B (same length as A).
    alpha : float
        Significance threshold.

    Returns
    -------
    Dict[str, float]
        Dictionary with 'statistic', 'p_value', and 'significant' keys.
    """
    a_arr = np.asarray(rewards_a, dtype=np.float64)
    b_arr = np.asarray(rewards_b, dtype=np.float64)

    min_len = min(len(a_arr), len(b_arr))
    a_arr, b_arr = a_arr[:min_len], b_arr[:min_len]

    statistic, p_value = stats.wilcoxon(a_arr, b_arr, alternative="two-sided")
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significant": float(p_value < alpha),
        "alpha": alpha,
    }


def independent_t_test(
    rewards_a: Sequence[float],
    rewards_b: Sequence[float],
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    Welch's independent-samples t-test for unpaired reward distributions.

    Parameters
    ----------
    rewards_a : Sequence[float]
        Rewards from agent A.
    rewards_b : Sequence[float]
        Rewards from agent B (can differ in length).
    alpha : float
        Significance threshold.

    Returns
    -------
    Dict[str, float]
        Dictionary with test statistics and significance flag.
    """
    a_arr = np.asarray(rewards_a, dtype=np.float64)
    b_arr = np.asarray(rewards_b, dtype=np.float64)

    statistic, p_value = stats.ttest_ind(a_arr, b_arr, equal_var=False)
    effect_size = (np.mean(a_arr) - np.mean(b_arr)) / (
        np.sqrt((np.std(a_arr) ** 2 + np.std(b_arr) ** 2) / 2.0) + 1e-8
    )
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "cohens_d": float(effect_size),
        "significant": float(p_value < alpha),
        "alpha": alpha,
    }


def compute_feature_reward_correlation(
    features: np.ndarray,
    rewards: Sequence[float],
    feature_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute Pearson and Spearman correlations between observation features
    and step-level reward.

    Parameters
    ----------
    features : np.ndarray
        Array of shape (T, D) — per-step observation features.
    rewards : Sequence[float]
        Per-step reward values, length T.
    feature_names : list of str, optional
        Names for each feature dimension.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['feature', 'pearson_r', 'pearson_p',
        'spearman_r', 'spearman_p'].
    """
    T, D = features.shape
    rewards_arr = np.asarray(rewards, dtype=np.float64)

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(D)]

    rows = []
    for i, name in enumerate(feature_names):
        col = features[:, i].astype(np.float64)
        pearson_r, pearson_p = stats.pearsonr(col, rewards_arr)
        spearman_r, spearman_p = stats.spearmanr(col, rewards_arr)
        rows.append(
            {
                "feature": name,
                "pearson_r": pearson_r,
                "pearson_p": pearson_p,
                "spearman_r": spearman_r,
                "spearman_p": spearman_p,
            }
        )

    df = pd.DataFrame(rows).set_index("feature")
    df = df.sort_values("pearson_r", key=abs, ascending=False)
    return df


def compute_hyperparameter_sensitivity(
    param_values: Sequence[float],
    mean_rewards: Sequence[float],
    param_name: str = "hyperparameter",
) -> pd.DataFrame:
    """
    Summarise how mean episode reward varies across hyperparameter values.

    Parameters
    ----------
    param_values : Sequence[float]
        Hyperparameter values evaluated.
    mean_rewards : Sequence[float]
        Corresponding mean episode rewards.
    param_name : str
        Name of the hyperparameter for display.

    Returns
    -------
    pd.DataFrame
        Sorted summary with rank and relative performance.
    """
    df = pd.DataFrame(
        {param_name: list(param_values), "mean_reward": list(mean_rewards)}
    ).sort_values("mean_reward", ascending=False)
    df["rank"] = range(1, len(df) + 1)
    best = df["mean_reward"].iloc[0]
    df["relative_perf"] = df["mean_reward"] / (best + 1e-8)
    return df.reset_index(drop=True)
