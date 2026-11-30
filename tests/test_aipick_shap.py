"""Synthetic offline tests; no real customer data or remote writes."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap")
lgb = pytest.importorskip("lightgbm")
from common.aipick_shap import (
    build_top3_shap_result, calculate_test_shap, expand_reason,
    get_top_shap_features, iter_test_shap_batches,
)


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(42)
    customers = 30
    catalog = ["P01", "P02", "P03", "P04"]
    frame = pd.DataFrame({
        "CUST_ID": np.repeat(np.arange(customers), len(catalog)),
        "PRODUCT": pd.Categorical(catalog * customers, categories=catalog),
        "A": np.repeat(rng.integers(0, 3, size=customers), len(catalog)),
    })
    labels = (frame["PRODUCT"].cat.codes == frame["A"]).astype(int)
    X = frame[["A", "PRODUCT"]].copy()
    split = 20 * len(catalog)
    ranker = lgb.LGBMRanker(n_estimators=20, num_leaves=7, min_child_samples=3,
                           learning_rate=0.1, n_jobs=1, verbosity=-1, random_state=42)
    ranker.fit(X.iloc[:split], labels.iloc[:split], group=[4] * 20,
               eval_set=[(X.iloc[split:], labels.iloc[split:])], eval_group=[[4] * 10],
               eval_at=[1, 3], callbacks=[lgb.early_stopping(5, verbose=False)])
    test = X.iloc[split:].copy()
    ranked = frame.iloc[split:].copy()
    ranked["rank_score"] = ranker.predict(test)
    ranked["rank"] = ranked.groupby("CUST_ID")["rank_score"].rank(
        method="first", ascending=False).astype(int)
    return ranker, test, ranked


def test_streaming_matches_full_reference(fitted):
    model, X, ranked = fitted
    # Retain tiny synthetic fixtures ONLY for parity testing.
    full = next(iter_test_shap_batches(model, X, ranked, batch_size=len(X)))
    nested, expected = build_top3_shap_result(full, list(X.columns))
    all_batches, top3_batches = [], []
    importance = calculate_test_shap(
        model, X, ranked, batch_size=7,
        on_individual_batch=all_batches.append, on_top3_batch=top3_batches.append,
    )
    reference = calculate_test_shap(model, X, ranked, batch_size=len(X))
    pd.testing.assert_frame_equal(importance, reference, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(pd.concat(all_batches, ignore_index=True), full)
    assert max(map(len, all_batches)) <= 7
    assert max(map(len, top3_batches)) <= 7
    actual = pd.concat(top3_batches, ignore_index=True).sort_values(
        ["CUST_ID", "rank"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    assert len(actual) == 30
    assert (actual.groupby("CUST_ID").size() == 3).all()
    assert len([c for c in actual if c.startswith("reason_")]) == 30
    for feature in X.columns:
        assert importance.set_index("feature").loc[feature, "mean_abs_shap"] == pytest.approx(
            full[f"{feature}_SHAP"].abs().mean())
    assert all(r["feature"] != "PRODUCT" and r["shap"] > 0
               for reasons in nested["recommend_reason"] for r in reasons)


def test_index_alignment_and_score_mismatch(fitted):
    model, X, ranked = fitted
    with pytest.raises(ValueError, match="unique"):
        calculate_test_shap(model, pd.concat([X, X.iloc[:1]]), ranked)
    bad = ranked.copy()
    bad.iloc[0, bad.columns.get_loc("A")] = 99
    with pytest.raises(AssertionError):
        calculate_test_shap(model, X, bad)
    bad = ranked.copy()
    bad["rank_score"] += 1
    with pytest.raises(AssertionError, match="reconstruct"):
        calculate_test_shap(model, X, bad)


def test_positive_reasons_and_fixed_empty_schema():
    row = pd.Series({"A_VALUE": "x", "A_SHAP": 0.5, "B_VALUE": "y", "B_SHAP": -9,
                     "C_VALUE": "z", "C_SHAP": 0.5, "PRODUCT_VALUE": "P01", "PRODUCT_SHAP": 7})
    reasons = get_top_shap_features(row, ["A", "B", "C"], top_n=10)
    assert [r["feature"] for r in reasons] == ["A", "C"]
    assert expand_reason(reasons)["reason_1_shap"] == 0.5
    frame = pd.DataFrame([{**row.to_dict(), "CUST_ID": "1", "PRODUCT": "P01", "rank": 1,
                           "rank_score": 1.0, "A_SHAP": 0.0, "C_SHAP": -1.0}])
    nested, flat = build_top3_shap_result(frame, ["A", "B", "C", "PRODUCT"])
    assert nested.iloc[0]["recommend_reason"] == []
    assert flat.filter(regex="^reason_").shape == (1, 30)
    assert flat.filter(regex="^reason_").isna().all().all()
    assert flat["reason_10_shap"].dtype == float
    _, empty = build_top3_shap_result(frame.assign(rank=4), ["A", "B", "C", "PRODUCT"])
    assert empty.empty and list(empty.columns) == list(flat.columns)


def test_sink_failure_propagates(fitted):
    model, X, ranked = fitted
    calls = 0

    def fail(batch):
        nonlocal calls
        calls += 1
        raise OSError("sink unavailable")

    with pytest.raises(OSError, match="sink unavailable"):
        calculate_test_shap(model, X, ranked, batch_size=7, on_top3_batch=fail)
    assert calls == 1


def test_generator_is_lazy_and_aggregate_only(fitted, monkeypatch):
    import common.aipick_shap as module
    model, X, ranked = fitted
    iterator = iter_test_shap_batches(model, X, ranked, batch_size=7)
    assert len(next(iterator)) == 7
    iterator.close()

    def forbidden(*args, **kwargs):
        raise AssertionError("aggregate-only path must not construct reasons")

    monkeypatch.setattr(module, "build_top3_shap_result", forbidden)
    importance = calculate_test_shap(model, X, ranked, batch_size=1)
    assert set(importance.feature) == {"A", "PRODUCT"}
