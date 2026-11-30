# AI Pick offline SHAP evaluation

The training notebook sections 37.1–37.6 reconstruct the trainer's supplied excerpts. The original incomplete excerpts are commented under TO; the FROM implementation is typed and documented. No feature selection, training changes, inference dependencies or customer-level artifact writes are introduced.

Install SHAP only in the approved training/evaluation environment. Local synthetic qualification: LightGBM 4.6.0, SHAP 0.50.0, pandas 2.2.3, NumPy 2.3.5. Run from repository root:

    python -m pytest -q tests/test_aipick_shap.py

Three focused tests passed locally for real synthetic ranker SHAP calculations, partial batches, global means, score additivity, mismatched values/indexes, positive-only reasons, stable ties, exclusion of PRODUCT, and fixed nullable reason columns. Actual trainer SHAP version, Spark/Databricks execution, MLflow 3.8.1 artifact upload and production business explanation requirements remain unverified. See the notebook for safe switches and the full source.

The helper retains all individual candidate explanations in memory, even with batched calculation. Do not collect an unbounded production dataset. No automatic individual artifact/table export. Only aggregate feature_importance_shap.csv is logged via the existing run. No API changes.
