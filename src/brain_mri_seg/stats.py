"""Significance tests for paired comparisons of runs on the same test patients.

The patient is the unit: the slices of one patient are correlated, so every run is first reduced to
one score per patient and the tests are paired on that score.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import visualization as viz
from .metrics import dice_from_counts, percentile_interval
from .results import load_paired_counts

SCORES = ("dice", "tumor_dice")
_EXACT_MAX_PATIENTS = 20  # 2**20 sign patterns is still cheap; beyond that the test is sampled


def patient_scores(counts: pd.DataFrame, metric: str = "dice") -> pd.Series:
    """One score per patient from a per-slice table (patient, tp, fp, fn, tn).

    dice        = Dice of the patient's summed pixel counts
    tumor_dice  = mean Dice of the patient's tumor slices (NaN for a patient without tumor)
    """
    if metric not in SCORES:
        raise ValueError(f"metric must be one of {SCORES}, got {metric!r}")
    if metric == "dice":
        sums = counts.groupby("patient")[["tp", "fp", "fn"]].sum()
        return pd.Series(dice_from_counts(sums["tp"], sums["fp"], sums["fn"]), index=sums.index, name="dice")
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    has_tumor = ((tp + fn) > 0).to_numpy()
    slice_dice = pd.Series(np.where(has_tumor, dice_from_counts(tp, fp, fn), np.nan),
                           index=counts["patient"].to_numpy())
    return slice_dice.groupby(level=0).mean().rename("tumor_dice")


def score_table(results_dir: str | Path, runs: list[str], split: str = "test", metric: str = "dice") -> pd.DataFrame:
    """Patients x runs table of `patient_scores`, restricted to the patients scored in every run.

    Raises ValueError when the runs were not evaluated on the same slices.
    """
    tables = load_paired_counts(results_dir, runs, split)
    return pd.DataFrame({run: patient_scores(counts, metric) for run, counts in tables.items()}).dropna()


def holm(p: list[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def sign_flip_test(diff: np.ndarray, n_samples: int = 100_000, seed: int = 0) -> float:
    """Two-sided paired permutation test of "the mean difference is 0".

    Under that hypothesis every difference is as likely to be +d as -d, so the observed mean is compared
    with the means of all 2**n sign flips (exact for up to 20 patients, a random sample of flips above).
    """
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    observed = abs(diff.mean())
    if n <= _EXACT_MAX_PATIENTS:
        bits = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
        signs = 2.0 * bits - 1.0
        means = np.abs((signs * diff).mean(axis=1))
    else:
        signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_samples, n))
        means = np.abs((signs * diff).mean(axis=1))
    return float(np.mean(means >= observed - 1e-12))


def bootstrap_mean_ci(diff: np.ndarray, n: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the mean difference, resampling patients with replacement."""
    diff = np.asarray(diff, dtype=float)
    picks = np.random.default_rng(seed).integers(len(diff), size=(n, len(diff)))
    return percentile_interval(diff[picks].mean(axis=1), level)


def paired_test(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Everything about "b minus a" over the same patients: effect, interval, p-values."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = b - a
    nonzero = diff[diff != 0]
    # scipy raises when every difference is 0: then there is nothing to detect and p = 1
    wilcoxon_p = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0
    spread = diff.std(ddof=1)
    lo, hi = bootstrap_mean_ci(diff, seed=seed)
    return {
        "mean_diff": float(diff.mean()),
        "ci_lo": lo,
        "ci_hi": hi,
        "dz": float(diff.mean() / spread) if spread > 0 else 0.0,
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
        "n": len(diff),
        "p_wilcoxon": wilcoxon_p,
        "p_permutation": sign_flip_test(diff, seed=seed),
    }


def friedman(scores: pd.DataFrame) -> dict[str, float] | None:
    """Global test that the runs (columns) differ, over the same patients (rows). None for fewer than
    3 runs, where the test is not defined (the paired tests cover two runs)."""
    if scores.shape[1] < 3:
        return None
    result = stats.friedmanchisquare(*[scores[c] for c in scores])
    return {"statistic": float(result.statistic), "p": float(result.pvalue)}


def average_ranks(scores: pd.DataFrame) -> pd.Series:
    """Mean rank of every run (column) over the patients (rows), best first. Rank 1 = highest score of the
    patient; ties share the mean of their ranks."""
    return scores.rank(axis=1, ascending=False).mean().sort_values()


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """Critical difference of the Nemenyi post-hoc test (Demšar 2006): two of k runs whose average ranks
    over n patients differ by more than this are significantly different."""
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * n)))


def cd_cliques(ranks: pd.Series, cd: float) -> list[list[str]]:
    """Maximal groups of runs (consecutive in rank order) whose average ranks span at most `cd`: no
    significant difference inside a group. A run alone is not a group."""
    names, values = list(ranks.index), ranks.to_numpy()
    spans = []
    for i in range(len(names)):
        j = max(j for j in range(i, len(names)) if values[j] - values[i] <= cd)
        if j > i and (not spans or j > spans[-1][1]):  # a span inside the previous one is not maximal
            spans.append((i, j))
    return [names[i:j + 1] for i, j in spans]


def ranks_markdown(ranks: pd.Series, cd: float, cliques: list[list[str]], n: int) -> str:
    lines = [f"Nemenyi post-hoc: average ranks over {n} patients (1 = best), critical difference "
             f"CD = {cd:.2f} (alpha = 0.05). Runs farther apart than CD differ significantly.\n",
             "| Run | Average rank |", "|---|---|"]
    lines += [f"| {run} | {rank:.2f} |" for run, rank in ranks.items()]
    groups = "; ".join(", ".join(group) for group in cliques) or "none"
    lines.append(f"\nGroups with no significant difference inside: {groups}\n")
    return "\n".join(lines)


def compare_pairs(scores: pd.DataFrame, pairs: list[tuple[str, str]], seed: int = 0) -> pd.DataFrame:
    """`paired_test` for every (a, b) pair of columns, with Holm-adjusted p-values across the pairs."""
    rows = [{"a": a, "b": b, **paired_test(scores[a], scores[b], seed=seed)} for a, b in pairs]
    table = pd.DataFrame(rows)
    table["p_wilcoxon_holm"] = holm(table["p_wilcoxon"])
    table["p_permutation_holm"] = holm(table["p_permutation"])
    return table


def baseline_pairs(baseline: str, runs: list[str]) -> list[tuple[str, str]]:
    return [(baseline, run) for run in runs]


def all_pairs(runs: list[str]) -> list[tuple[str, str]]:
    return list(combinations(runs, 2))


def tests_markdown(table: pd.DataFrame) -> str:
    """Readable table of `compare_pairs` (b minus a; p-values adjusted with Holm)."""
    lines = [
        "| A (reference) | B | Δ mean (95% CI) | dz | B better / worse | Wilcoxon p (Holm) | Permutation p (Holm) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        lines.append(
            f"| {r.a} | {r.b} | {r.mean_diff:+.3f} ({r.ci_lo:+.3f}, {r.ci_hi:+.3f}) | {r.dz:+.2f} | "
            f"{r.better} / {r.worse} of {r.n} | {r.p_wilcoxon:.3f} ({r.p_wilcoxon_holm:.3f}) | "
            f"{r.p_permutation:.3f} ({r.p_permutation_holm:.3f}) |")
    return "\n".join(lines) + "\n"


def write_report(results_dir: str | Path, baseline: str, runs: list[str], split: str = "test",
                 every_pair: bool = False, seed: int = 0) -> str:
    """For every score in SCORES: Friedman over all runs with the Nemenyi critical-difference diagram, then
    the paired tests of every run against the baseline (and of all pairs).
    Writes <results_dir>/stat_tests.{csv,md} and cd_<score>.pdf, and returns the markdown."""
    results_dir = Path(results_dir)
    everyone = [baseline, *runs]
    csv_parts, md = [], []
    for metric in SCORES:
        scores = score_table(results_dir, everyone, split, metric)
        md.append(f"## {metric} per patient ({len(scores)} patients, {len(everyone)} runs)\n")
        g = friedman(scores)
        md.append(f"Friedman over all runs: chi2 = {g['statistic']:.2f}, p = {g['p']:.3f}\n" if g else
                  "Friedman over all runs: needs at least 3 runs.\n")
        if g:
            ranks, cd = average_ranks(scores), nemenyi_cd(scores.shape[1], len(scores))
            cliques = cd_cliques(ranks, cd)
            md.append(ranks_markdown(ranks, cd, cliques, len(scores)))
            if g["p"] >= 0.05:
                md.append("Friedman is not significant: the ranks above are descriptive only.\n")
            fig = viz.plot_cd_diagram(ranks, cd, cliques, title=f"{metric} per patient")
            viz.save_figure(fig, results_dir / f"cd_{metric}.pdf")
        tables = {"baseline": compare_pairs(scores, baseline_pairs(baseline, runs), seed)}
        if every_pair:
            tables["all pairs"] = compare_pairs(scores, all_pairs(everyone), seed)
        for name, table in tables.items():
            md += [f"### {name} (difference B - A, Holm over {len(table)} tests)\n", tests_markdown(table)]
            csv_parts.append(table.assign(score=metric, family=name))
    md.append("With few patients the tests have low power: a large p-value is not evidence that two runs are equal.\n")
    text = "\n".join(md)
    pd.concat(csv_parts, ignore_index=True).to_csv(results_dir / "stat_tests.csv", index=False)
    (results_dir / "stat_tests.md").write_text(text)
    return text
