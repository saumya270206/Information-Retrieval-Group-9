"""Unit tests for member5/src/m5_fusion_v2.py and m5_evidence_rerank.py (synthetic inputs, no artifacts needed)."""
import os, sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "member5", "src"))

import m5_fusion_v2 as fv  # noqa: E402
import m5_evidence_rerank as er  # noqa: E402

NUM_COLS = ["c_n_quantities", "c_has_quantity", "c_has_year", "c_has_scale_word", "c_has_bound", "c_has_approx",
            "c_has_change", "c_has_percent", "c_has_currency", "raw_number_overlap", "raw_number_overlap_top1",
            "frac_match", "any_match", "match_top1", "partial_match", "comparator_agree", "frac_conflict",
            "any_conflict", "frac_conflict_lenient", "pct_pp_mismatch", "conflict_with_debunk_cue",
            "match_with_debunk_cue", "min_rel_err", "has_aligned_pair", "year_found", "min_year_gap", "has_year_gap",
            "period_unknown_frac", "frac_unknown", "n_evidence"]


def _raw(n=40, seeds=2, rng=np.random.default_rng(0)):
    ids = [f"val_{i:05d}" for i in range(n)]
    mk = lambda: pd.DataFrame(rng.normal(size=(n, 3)) * 2, index=ids, columns=fv.LCOLS)
    num = pd.DataFrame(rng.integers(0, 2, size=(n, len(NUM_COLS))).astype(float), index=ids, columns=NUM_COLS)
    return {"claim": [mk() for _ in range(seeds)], "evid": [mk() for _ in range(seeds)], "num": num}, ids


@pytest.mark.parametrize("variant", fv.VARIANTS)
def test_build_features_finite_and_aligned(variant):
    raw, ids = _raw()
    X = fv.build_features(raw, ids[::-1], variant)
    assert list(X.index) == ids[::-1]
    assert np.isfinite(X.values).all()
    assert X.shape[1] >= 6


def test_feature_counts():
    raw, ids = _raw()
    n = {v: fv.build_features(raw, ids, v).shape[1] for v in fv.VARIANTS}
    assert n["F3"] == 6 and n["F5"] == 36 and n["B_sel"] == 6 + len(fv.SEL)
    assert n["B_int"] == n["B_sel"] + 3 * len(fv.INTERACT)
    assert n["C_seeds"] == 6 * 2                       # every seed of both verifiers


def test_f3_matches_v1_log_softmax_of_mean_logits():
    raw, ids = _raw()
    X = fv.build_features(raw, ids, "F3")
    m = (raw["evid"][0].values + raw["evid"][1].values) / 2
    ref = m - np.log(np.exp(m).sum(1, keepdims=True))
    assert np.allclose(X[[f"evid_lp_{l}" for l in fv.LABELS]].values, ref)


def test_interaction_is_zero_without_alignment():
    raw, ids = _raw()
    raw["num"]["any_match"] = 0.0
    X = fv.build_features(raw, ids, "B_int")
    assert (X[[c for c in X.columns if c.endswith("_x_any_match")]].values == 0).all()


def test_crossfit_offsets_do_not_use_own_fold():
    y = np.array(["True", "Conflicting", "False"] * 20)
    P = np.full((60, 3), 1 / 3)
    fold = np.repeat(np.arange(5), 12)
    _, pred, _ = fv.crossfit_predict([(P, fold)], y)
    assert len(pred) == 60 and set(pred) <= set(fv.LABELS)


def test_rerank_bonus_only_moves_aligned_passages():
    ce = [3.0, 2.5, 2.0, 1.9, 1.0]
    assert er.rerank(ce, [0, 0, 0, 0, 0], [0] * 5, 1.0) == [0, 1, 2, 3, 4]
    assert er.rerank(ce, [0, 0, 0, 1, 0], [0] * 5, 1.0)[:3] == [0, 3, 1]     # 1.9 + 1 = 2.9
    assert er.rerank(ce, [0, 0, 0, 1, 0], [0] * 5, 2.0)[:3] == [3, 0, 1]     # 1.9 + 2 = 3.9


def test_rerank_metrics():
    m = er.metrics(["IRRELEVANT", "REFUTES", "RELATED", "SUPPORTS", "IRRELEVANT"])
    assert m["supref_hit3"] == 1 and m["supref_n3"] == 1 and m["refute_hit3"] == 1 and m["mrr5"] == 0.5


def test_alignment_flags_ignore_raw_digit_overlap():
    # same digits, different property/unit: must not count as aligned
    al, _ = er.alignment_flags("Unemployment fell to 5% in 2019.", "2019-03-01  the team won 5 matches in a row.")
    assert al == 0.0
    al, yr = er.alignment_flags("Unemployment fell to 5% in 2019.", "in 2019 the unemployment rate fell to 5%.")
    assert al == 1.0 and yr == 1.0


@pytest.mark.parametrize("text,styled", [
    ("Says the military accounts for about 10 percent of Florida's economy.", True),
    ('Obama said "we will cut the deficit in half".', True),
    ("says ohio has 77 job training programs.", True),
    ("Sayscorp grew 5% in 2019.", False),                      # word boundary: not the house-style "says"
    ("unemployment fell to 5% in 2019.", False),
])
def test_style_detector_agrees_between_scripts(text, styled):
    import m5_error_analysis as ea
    assert fv.is_styled(text) is styled
    assert ea.is_styled(text) is styled


def test_s_style_features():
    raw, ids = _raw()
    raw["styled"] = pd.Series([float(i % 2) for i in range(len(ids))], index=ids)
    X = fv.build_features(raw, ids, "S_style")
    assert X.shape[1] == 13
    assert (X.loc[ids[0], [c for c in X.columns if c.startswith("styled_x_")]] == 0).all()
