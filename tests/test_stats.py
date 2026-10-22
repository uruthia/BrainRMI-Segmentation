import numpy as np
import pandas as pd
import pytest

from brain_mri_seg.stats import (average_ranks, bootstrap_mean_ci, cd_cliques, compare_pairs, friedman, holm,
                                 nemenyi_cd, paired_test, patient_scores, score_table, sign_flip_test, write_report)


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # capped at 1 and never decreasing along the sorted p


def test_sign_flip_exact_for_all_positive_differences():
    # only the two extreme sign patterns (all + / all -) reach the observed mean: p = 2 / 2**n
    assert sign_flip_test(np.array([0.1, 0.2, 0.3, 0.4, 0.5])) == pytest.approx(2 / 32)


def test_no_difference_gives_p_one():
    a = np.array([0.8, 0.7, 0.9, 0.6])
    result = paired_test(a, a.copy())
    assert result["p_permutation"] == 1.0 and result["p_wilcoxon"] == 1.0
    assert (result["mean_diff"], result["better"], result["worse"]) == (0.0, 0, 0)


def test_consistent_gain_is_detected_and_noise_is_not():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.6, 0.9, size=17)
    gain = paired_test(a, a + 0.02 + rng.normal(0, 0.002, size=17))
    assert gain["p_wilcoxon"] < 0.001 and gain["p_permutation"] < 0.001
    assert gain["better"] == 17 and gain["ci_lo"] > 0
    signs = np.where(np.arange(17) % 2 == 0, 1.0, -1.0)  # differences of balanced sign: nothing to detect
    noise = paired_test(a, a + signs * np.linspace(0.01, 0.05, 17))
    assert noise["p_permutation"] > 0.05 and noise["ci_lo"] < 0 < noise["ci_hi"]


def test_bootstrap_interval_contains_the_mean():
    diff = np.array([0.01, 0.03, -0.01, 0.02, 0.04])
    lo, hi = bootstrap_mean_ci(diff, n=500)
    assert lo <= diff.mean() <= hi


def _two_patients():
    # patient A: one tumor slice predicted perfectly + one empty slice with a false positive
    # patient B: one tumor slice with half of it missed
    return pd.DataFrame({
        "patient": ["A", "A", "B"],
        "tp": [10, 0, 5], "fp": [0, 4, 0], "fn": [0, 0, 5], "tn": [90, 96, 90],
    })


def test_patient_scores():
    dice = patient_scores(_two_patients(), "dice")
    assert dice["A"] == pytest.approx(2 * 10 / (2 * 10 + 4))
    assert dice["B"] == pytest.approx(2 * 5 / (2 * 5 + 5))
    tumor = patient_scores(_two_patients(), "tumor_dice")  # the empty slice of A does not count
    assert tumor["A"] == pytest.approx(1.0) and tumor["B"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        patient_scores(_two_patients(), "iou")


def test_compare_pairs_and_friedman():
    rng = np.random.default_rng(1)
    base = rng.uniform(0.6, 0.9, size=12)
    scores = pd.DataFrame({"base": base, "better": base + 0.03 + rng.normal(0, 0.003, 12),
                           "same": base + rng.normal(0, 0.05, 12)})
    table = compare_pairs(scores, [("base", "better"), ("base", "same")])
    assert table.loc[0, "p_permutation_holm"] < 0.05 < table.loc[1, "p_permutation_holm"]
    assert (table["p_wilcoxon_holm"] >= table["p_wilcoxon"]).all()
    assert friedman(scores)["p"] < 0.05


def test_average_ranks_best_first_with_shared_ties():
    scores = pd.DataFrame({"a": [0.9, 0.8], "b": [0.7, 0.8], "c": [0.5, 0.6]})
    ranks = average_ranks(scores)
    assert list(ranks.index) == ["a", "b", "c"]
    assert ranks.to_list() == pytest.approx([1.25, 1.75, 3.0])  # patient 2: a and b tie on ranks 1 and 2


def test_nemenyi_cd_matches_demsar_table():
    # q_0.05 = 2.728 for 5 runs (Demšar 2006, table 5): CD = q * sqrt(k (k + 1) / (6 n))
    assert nemenyi_cd(5, 17) == pytest.approx(2.728 * np.sqrt(30 / 102), abs=1e-3)
    assert nemenyi_cd(5, 100) < nemenyi_cd(5, 17)  # more patients, finer resolution


def test_cd_cliques_are_maximal_groups():
    ranks = pd.Series({"a": 1.0, "b": 1.5, "c": 2.2, "d": 3.5})
    assert cd_cliques(ranks, 1.0) == [["a", "b"], ["b", "c"]]  # d is alone, ["b", "c"] is not inside ["a", "b"]
    assert cd_cliques(ranks, 3.0) == [["a", "b", "c", "d"]]
    assert cd_cliques(ranks, 0.1) == []


def _write_run(results_dir, run, tp):
    """A run with three slices of patients A, A, B and the given true positives (out of 10 tumor pixels)."""
    counts = pd.DataFrame({"patient": ["A", "A", "B"], "slice_num": [1, 2, 1], "tp": tp,
                           "fp": [0, 0, 0], "fn": [10 - t for t in tp], "tn": [90, 90, 90]})
    (results_dir / run).mkdir()
    counts.to_csv(results_dir / run / "per_slice_test.csv", index=False)


def test_friedman_needs_three_runs_and_the_report_still_works(tmp_path):
    _write_run(tmp_path, "base", [5, 6, 7])
    _write_run(tmp_path, "other", [8, 9, 9])
    assert friedman(score_table(tmp_path, ["base", "other"])) is None
    text = write_report(tmp_path, "base", ["other"])
    assert "needs at least 3 runs" in text and (tmp_path / "stat_tests.csv").is_file()


def test_runs_on_different_slices_are_rejected(tmp_path):
    _write_run(tmp_path, "base", [5, 6, 7])
    (tmp_path / "short").mkdir()
    pd.read_csv(tmp_path / "base" / "per_slice_test.csv").iloc[:2].to_csv(tmp_path / "short" / "per_slice_test.csv")
    with pytest.raises(ValueError, match="same test slices"):
        score_table(tmp_path, ["base", "short"])


def test_report_draws_the_cd_diagram_from_three_runs(tmp_path):
    _write_run(tmp_path, "base", [5, 6, 7])
    _write_run(tmp_path, "other", [8, 9, 9])
    _write_run(tmp_path, "third", [2, 3, 4])
    text = write_report(tmp_path, "base", ["other", "third"])
    assert "critical difference" in text
    assert (tmp_path / "cd_dice.pdf").is_file() and (tmp_path / "cd_tumor_dice.pdf").is_file()
