"""Local tracking tests; no Databricks credentials or remote writes."""
import math
from pathlib import Path

import mlflow
import pytest

from external_utils.mlflow_tools import (
    get_run_summary, log_run_contents, log_training_run, select_experiment,
)


@pytest.fixture
def tracking(tmp_path):
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri("sqlite:///" + str(tmp_path / "tracking.db"))
    root = tmp_path / "artifacts"
    root.mkdir()
    experiment_id = mlflow.create_experiment("study", artifact_location=root.as_uri())
    try:
        yield experiment_id, root
    finally:
        if mlflow.active_run():
            mlflow.end_run()
        mlflow.set_tracking_uri(previous)


def test_model_free_run(tracking, tmp_path):
    experiment_id, root = tracking
    experiment = select_experiment("study", expected_artifact_location=root.as_uri())
    assert experiment.experiment_id == experiment_id
    path = tmp_path / "result.csv"
    path.write_text("metric,value\nscore,0.5\n")
    result = log_training_run(experiment_id, "evaluation", params={"seed": 42},
                              metrics={"score": 0.5}, tags={"project": "test"},
                              artifacts={path: "evaluation"})
    assert mlflow.active_run() is None
    assert result["model_uri"] is None
    summary = get_run_summary(result["run_id"])
    assert summary["status"] == "FINISHED"
    assert summary["params"]["seed"] == "42"
    assert summary["metrics"]["score"] == 0.5
    assert summary["tags"]["project"] == "test"
    assert Path(mlflow.artifacts.download_artifacts(
        run_id=result["run_id"], artifact_path="evaluation/result.csv")).read_text() == path.read_text()


def test_existing_run_is_not_closed(tracking):
    experiment_id, _ = tracking
    with mlflow.start_run(experiment_id=experiment_id) as run:
        assert log_run_contents(metrics={"score": 1.0}) is None
        assert mlflow.active_run().info.run_id == run.info.run_id
        with pytest.raises(RuntimeError, match="active"):
            log_training_run(experiment_id, "nested")


def test_invalid_input_preflight(tracking, tmp_path):
    experiment_id, _ = tracking
    with pytest.raises(ValueError, match="finite"):
        log_training_run(experiment_id, "bad", metrics={"score": math.nan})
    with pytest.raises(FileNotFoundError):
        log_training_run(experiment_id, "bad", artifacts={tmp_path / "missing": "evaluation"})
    with pytest.raises(ValueError, match="not found"):
        select_experiment("missing")
    with pytest.raises(ValueError, match="location"):
        select_experiment("study", expected_artifact_location="wrong")
    assert mlflow.search_runs(experiment_ids=[experiment_id]).empty


def test_callback_failure_marks_run_failed(tracking):
    experiment_id, _ = tracking

    def fail():
        raise RuntimeError("fixture failure")

    with pytest.raises(RuntimeError, match="fixture failure"):
        log_training_run(experiment_id, "failure", model_logger=fail)
    assert mlflow.active_run() is None
    runs = mlflow.search_runs(experiment_ids=[experiment_id])
    assert list(runs["status"]) == ["FAILED"]


def test_model_callback_and_signature(tracking, tmp_path):
    import mlflow.pyfunc
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema
    from external_utils.mlflow_tools import download_model, read_model_signature

    class Identity(mlflow.pyfunc.PythonModel):
        def predict(self, context, model_input, params=None):
            return model_input

    experiment_id, _ = tracking
    signature = ModelSignature(Schema([ColSpec("double", "value")]),
                               Schema([ColSpec("double", "value")]))
    result = log_training_run(
        experiment_id, "model", metrics={"score": 1.0},
        model_logger=lambda: mlflow.pyfunc.log_model(
            name="model", python_model=Identity(), signature=signature),
    )
    assert result["model_uri"]
    package = download_model(result["model_uri"], destination=tmp_path)
    assert read_model_signature(package).inputs.input_names() == ["value"]
