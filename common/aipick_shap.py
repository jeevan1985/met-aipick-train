"""Offline SHAP evaluation for the fitted AI Pick LightGBM ranker."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from lightgbm import LGBMRanker


def calculate_test_shap(
    ranker_model: LGBMRanker,
    X_test: pd.DataFrame,
    rank_test_pd: pd.DataFrame,
    *,
    batch_size: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Explain all TEST candidate scores and return global and individual results.

    Use the fitted model and original categorical dtypes. The ranking table must
    contain the same original indexed candidate rows as X_test, with CUST_ID,
    PRODUCT, rank_score and rank. SHAP is evaluated in batches, but individual
    results are retained in memory; use only an approved, bounded evaluation set.
    No training, feature selection, model changes or artifact writes occur here.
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
    # Compare actual input values, not only indexes. Preserve original row lineage.
    aligned = rank_test_pd.loc[X_test.index]
    pd.testing.assert_frame_equal(X_test, aligned[feature_cols])
    info_cols = ["CUST_ID", "PRODUCT", "rank_score", "rank"]
    if aligned[info_cols].isna().any().any() or aligned.duplicated(["CUST_ID", "PRODUCT"]).any():
        raise ValueError("Invalid customer/product ranking records")
    if not np.isfinite(aligned["rank_score"].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite ranking scores")

    # Explain the same raw ranking output and boosting iterations as predict().
    explainer = shap.TreeExplainer(ranker_model, model_output="raw")
    tree_limit = ranker_model.best_iteration_ or -1
    global_abs_shap_sum = np.zeros(len(feature_cols), dtype="float64")
    global_row_count = 0
    individual_shap_list = []

    for start in range(0, len(X_test), batch_size):
        end = min(start + batch_size, len(X_test))
        X_batch = X_test.iloc[start:end].copy()
        shap_batch = explainer.shap_values(X_batch, tree_limit=tree_limit)
        # Older SHAP versions may return a list; the ranker has one output.
        if isinstance(shap_batch, list):
            if len(shap_batch) != 1:
                raise ValueError("Expected exactly one SHAP output for LambdaRank")
            shap_batch = shap_batch[0]
        shap_batch = np.asarray(shap_batch, dtype=float)
        if shap_batch.shape != X_batch.shape or not np.isfinite(shap_batch).all():
            raise ValueError("Invalid SHAP values or feature shape")

        batch_info = aligned.loc[X_batch.index, info_cols].copy()
        baseline = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
        if baseline.size != 1 or not np.isfinite(baseline).all():
            raise ValueError("Expected one finite SHAP baseline")
        np.testing.assert_allclose(
            baseline[0] + shap_batch.sum(axis=1),
            batch_info["rank_score"].to_numpy(dtype=float),
            rtol=1e-5, atol=1e-6,
            err_msg="SHAP contributions do not reconstruct the stored ranking scores",
        )

        # Global importance: sum magnitudes across ALL candidate rows.
        global_abs_shap_sum += np.abs(shap_batch).sum(axis=0)
        global_row_count += len(X_batch)

        # Individual explanations: identity + original values + signed contributions.
        shap_batch_df = pd.DataFrame(
            shap_batch, columns=[f"{c}_SHAP" for c in feature_cols],
            index=X_batch.index,
        )
        value_batch_df = X_batch[feature_cols].add_suffix("_VALUE")
        batch_result = pd.concat([
            batch_info.reset_index(drop=True),
            value_batch_df.reset_index(drop=True),
            shap_batch_df.reset_index(drop=True),
        ], axis=1)
        individual_shap_list.append(batch_result)

    shap_importance_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": global_abs_shap_sum / global_row_count,
    }).sort_values("mean_abs_shap", ascending=False, kind="stable").reset_index(drop=True)
    individual_shap_pd = pd.concat(individual_shap_list, ignore_index=True)
    return shap_importance_df, individual_shap_pd


def get_top_shap_features(
    row: pd.Series, feature_cols: list[str], top_n: int = 10,
) -> list[dict[str, Any]]:
    """Return up to top_n strictly positive contributors in descending order.

    Each reason contains its feature name, original input value and signed SHAP
    contribution under the keys feature, value and shap. Callers exclude PRODUCT
    from feature_cols when selecting recommendation reasons, not model inputs.
    Equal contributions retain the supplied feature order. Zero positive
    contributions produce an empty list; no negative reasons are fabricated.
    """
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
    """Flatten a reason list into reason_i, reason_i_value and reason_i_shap."""
    result = {}
    for i, reason in enumerate(reason_list, start=1):
        result[f"reason_{i}"] = reason["feature"]
        result[f"reason_{i}_value"] = reason["value"]
        result[f"reason_{i}_shap"] = reason["shap"]
    return pd.Series(result, dtype=object)


def build_top3_shap_result(
    individual_shap_pd: pd.DataFrame, feature_cols: list[str], *, top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return top-three products with nested reasons and a flat fixed-width table.

    Preserve all existing identity, feature-value and SHAP columns. The flat
    table replaces recommend_reason with three columns per requested reason;
    missing reasons remain null, including when no positive contribution exists.
    This is evaluation/postprocessing only; it never changes product ranks.
    """
    if type(top_n) is not int or top_n < 0:
        raise ValueError("top_n must be a nonnegative integer")
    reason_feature_cols = [c for c in feature_cols if c != "PRODUCT"]
    top3_shap_pd = individual_shap_pd[individual_shap_pd["rank"] <= 3].sort_values(
        ["CUST_ID", "rank"]
    ).copy()
    # Equivalent final result to generating reasons for all rows then filtering.
    top3_shap_pd["recommend_reason"] = [
        get_top_shap_features(row, reason_feature_cols, top_n)
        for _, row in top3_shap_pd.iterrows()
    ]
    reason_columns = [name for i in range(1, top_n + 1) for name in (
        f"reason_{i}", f"reason_{i}_value", f"reason_{i}_shap"
    )]
    reason_expand_pd = pd.DataFrame([
        expand_reason(reasons) for reasons in top3_shap_pd["recommend_reason"]
    ]).reindex(columns=reason_columns)
    # SHAP contribution columns remain numeric even when every reason is absent.
    for i in range(1, top_n + 1):
        column = f"reason_{i}_shap"
        reason_expand_pd[column] = reason_expand_pd[column].astype(float)
    top3_shap_result_pd = pd.concat([
        top3_shap_pd.drop(columns=["recommend_reason"]).reset_index(drop=True),
        reason_expand_pd.reset_index(drop=True),
    ], axis=1)
    return top3_shap_pd, top3_shap_result_pd
