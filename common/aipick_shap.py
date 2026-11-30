"""Batched offline SHAP evaluation for the fitted AI Pick LightGBM ranker."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from lightgbm import LGBMRanker


BatchSink = Callable[[pd.DataFrame], None]


def iter_test_shap_batches(
    ranker_model: LGBMRanker,
    X_test: pd.DataFrame,
    rank_test_pd: pd.DataFrame,
    *,
    batch_size: int = 1000,
) -> Iterator[pd.DataFrame]:
    """Yield one checked SHAP batch at a time, without retaining earlier batches.

    Inputs must preserve original indexed customer/product lineage, fitted
    feature order and categorical dtypes. Both input tables remain in memory;
    this generator bounds additional explanation memory, not input memory.
    Consume every batch to obtain a complete TEST evaluation.
    """
    import shap

    if type(batch_size) is not int or batch_size <= 0 or X_test.empty:
        raise ValueError("Positive batch_size and nonempty TEST data are required")
    feature_cols = X_test.columns.tolist()
    if feature_cols != ranker_model.booster_.feature_name():
        raise ValueError("TEST feature names/order differ from the fitted model")
    if not X_test.index.is_unique or not rank_test_pd.index.is_unique:
        raise ValueError("TEST and ranking indexes must be unique")
    if len(X_test) != len(rank_test_pd) or not X_test.index.isin(rank_test_pd.index).all():
        raise ValueError("TEST and ranking rows do not match")
    info_cols = ["CUST_ID", "PRODUCT", "rank_score", "rank"]
    if rank_test_pd.duplicated(["CUST_ID", "PRODUCT"]).any():
        raise ValueError("Duplicate customer/product ranking records")

    explainer = shap.TreeExplainer(ranker_model, model_output="raw")
    tree_limit = ranker_model.best_iteration_ or -1

    for start in range(0, len(X_test), batch_size):
        end = min(start + batch_size, len(X_test))
        X_batch = X_test.iloc[start:end].copy()
        aligned = rank_test_pd.loc[X_batch.index]
        pd.testing.assert_frame_equal(X_batch, aligned[feature_cols])
        batch_info = aligned[info_cols].copy()
        if batch_info.isna().any().any():
            raise ValueError("Missing customer/product ranking information")
        scores = batch_info["rank_score"].to_numpy(dtype=float)
        ranks = batch_info["rank"].to_numpy(dtype=float)
        if not np.isfinite(scores).all() or not np.isfinite(ranks).all() or (
            (ranks < 1) | (ranks != np.floor(ranks))
        ).any():
            raise ValueError("Invalid ranking scores or ranks")

        shap_batch = explainer.shap_values(X_batch, tree_limit=tree_limit)
        if isinstance(shap_batch, list):
            if len(shap_batch) != 1:
                raise ValueError("Expected exactly one SHAP output for LambdaRank")
            shap_batch = shap_batch[0]
        shap_batch = np.asarray(shap_batch, dtype=float)
        if shap_batch.shape != X_batch.shape or not np.isfinite(shap_batch).all():
            raise ValueError("Invalid SHAP values or feature shape")
        baseline = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
        if baseline.size != 1 or not np.isfinite(baseline).all():
            raise ValueError("Expected one finite SHAP baseline")
        np.testing.assert_allclose(
            baseline[0] + shap_batch.sum(axis=1), scores,
            rtol=1e-5, atol=1e-6,
            err_msg="SHAP contributions do not reconstruct the stored ranking scores",
        )

        shap_batch_df = pd.DataFrame(
            shap_batch, columns=[f"{c}_SHAP" for c in feature_cols],
            index=X_batch.index,
        )
        value_batch_df = X_batch[feature_cols].add_suffix("_VALUE")
        yield pd.concat([
            batch_info.reset_index(drop=True),
            value_batch_df.reset_index(drop=True),
            shap_batch_df.reset_index(drop=True),
        ], axis=1)


def calculate_test_shap(
    ranker_model: LGBMRanker,
    X_test: pd.DataFrame,
    rank_test_pd: pd.DataFrame,
    *,
    batch_size: int = 1000,
    top_n: int = 10,
    on_top3_batch: BatchSink | None = None,
    on_individual_batch: BatchSink | None = None,
) -> pd.DataFrame:
    """Return global importance; optionally stream full or top-three explanations.

    All TEST candidates contribute to the global mean. Sinks receive one batch
    at a time and must consume/write it synchronously without accumulating it.
    Top-three sinks receive flattened reasons with the fixed column schema.
    No sink means no individual output is retained. The caller owns any output
    storage, authorization, completion marker and retry policy. A sink failure
    propagates; no successful aggregate is returned for an incomplete run.
    Global ordering of output rows is not guaranteed across batch boundaries.
    """
    if type(top_n) is not int or top_n < 0:
        raise ValueError("top_n must be a nonnegative integer")
    feature_cols = X_test.columns.tolist()
    shap_cols = [f"{c}_SHAP" for c in feature_cols]
    global_abs_shap_sum = np.zeros(len(feature_cols), dtype="float64")
    global_row_count = 0

    for batch_result in iter_test_shap_batches(
        ranker_model, X_test, rank_test_pd, batch_size=batch_size,
    ):
        global_abs_shap_sum += np.abs(batch_result[shap_cols].to_numpy()).sum(axis=0)
        global_row_count += len(batch_result)
        if on_top3_batch is not None:
            _, flat = build_top3_shap_result(batch_result, feature_cols, top_n=top_n)
            if not flat.empty:
                on_top3_batch(flat)
        if on_individual_batch is not None:
            on_individual_batch(batch_result)

    if global_row_count != len(X_test) or global_row_count == 0:
        raise ValueError("Incomplete TEST SHAP evaluation")
    return pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": global_abs_shap_sum / global_row_count,
    }).sort_values("mean_abs_shap", ascending=False, kind="stable").reset_index(drop=True)


def get_top_shap_features(
    row: pd.Series, feature_cols: list[str], top_n: int = 10,
) -> list[dict[str, Any]]:
    """Return up to top_n strictly positive contributors, with stable tie order."""
    if type(top_n) is not int or top_n < 0:
        raise ValueError("top_n must be a nonnegative integer")
    values = pd.Series({c: row[f"{c}_SHAP"] for c in feature_cols}, dtype=float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Nonfinite SHAP contribution")
    top_features = values[values > 0].sort_values(
        ascending=False, kind="stable"
    ).head(top_n).index.tolist()
    return [
        {"feature": c, "value": row[f"{c}_VALUE"], "shap": float(row[f"{c}_SHAP"])}
        for c in top_features
    ]


def expand_reason(reason_list: list[dict[str, Any]]) -> pd.Series:
    """Flatten reasons to reason_i, reason_i_value and reason_i_shap columns."""
    result = {}
    for i, reason in enumerate(reason_list, start=1):
        result[f"reason_{i}"] = reason["feature"]
        result[f"reason_{i}_value"] = reason["value"]
        result[f"reason_{i}_shap"] = reason["shap"]
    return pd.Series(result, dtype=object)


def build_top3_shap_result(
    individual_shap_pd: pd.DataFrame, feature_cols: list[str], *, top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flatten positive reasons for pre-ranked top-three rows in one batch.

    PRODUCT is excluded only from reasons. No ranks are recalculated. Missing
    reasons are null, and each requested reason has three fixed columns.
    """
    if type(top_n) is not int or top_n < 0:
        raise ValueError("top_n must be a nonnegative integer")
    reason_feature_cols = [c for c in feature_cols if c != "PRODUCT"]
    top3_shap_pd = individual_shap_pd[individual_shap_pd["rank"] <= 3].sort_values(
        ["CUST_ID", "rank"]
    ).copy()
    top3_shap_pd["recommend_reason"] = [
        get_top_shap_features(row, reason_feature_cols, top_n)
        for _, row in top3_shap_pd.iterrows()
    ]
    reason_columns = [name for i in range(1, top_n + 1) for name in (
        f"reason_{i}", f"reason_{i}_value", f"reason_{i}_shap"
    )]
    reason_expand_pd = pd.DataFrame([
        expand_reason(reasons) for reasons in top3_shap_pd["recommend_reason"]
    ], index=range(len(top3_shap_pd))).reindex(columns=reason_columns)
    for i in range(1, top_n + 1):
        column = f"reason_{i}_shap"
        reason_expand_pd[column] = reason_expand_pd[column].astype(float)
    top3_shap_result_pd = pd.concat([
        top3_shap_pd.drop(columns=["recommend_reason"]).reset_index(drop=True),
        reason_expand_pd.reset_index(drop=True),
    ], axis=1)
    return top3_shap_pd, top3_shap_result_pd
