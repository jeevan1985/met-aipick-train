# Reusable MLflow utilities

[Practical Databricks tutorial](mlflow_training_guide.ipynb) · [Python module](mlflow_tools.py)

Target: MLflow 3.8.1, Python 3.10+. Install from the approved package source (requirements.txt). The module does not import LightGBM, XGBoost, Spark or Pandas. MLflow itself has its own dependencies. Place mlflow_tools.py in the existing common package and ensure its parent is on the import path. For VBP Databricks imports rooted under workflow, use the same workspace import layout as common/vbp_review_contract.py.

- select_experiment: existing experiment selection and optional artifact-root validation.
- log_training_run: one new completed-run logging call.
- log_run_contents: logging in an existing active run; caller owns run lifecycle.
- download_model, read_model_signature, register_model, get_run_summary: explicit model retrieval, schema inspection, registration and read-only tracking summary.

Only the caller knows the training metrics, input signature and model flavor. Do not use the helper to log real private rows or secrets. No automatic registration (unless explicitly requested inside a caller-provided callback), retries, or deployment. Earlier writes can remain after failure. Validate real workspace privileges, storage, approved artifacts and dependency versions before use.

The tutorial defaults to no remote calls. It uses the same helper source for both AI Pick and VBP; the full source snapshot is included for learning. To verify locally: python -m pytest -q tests/test_mlflow_tools.py (requires MLflow 3.8.1 and pytest). These tests create temporary local SQLite tracking databases, not a real Databricks experiment.
