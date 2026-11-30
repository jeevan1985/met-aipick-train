"""Small, framework-independent MLflow 3.x helpers for completed training runs."""
from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping
from numbers import Real
from pathlib import Path, PurePosixPath
from typing import Any, TypedDict

import mlflow
from mlflow.entities import Experiment
from mlflow.models import Model, ModelSignature
from mlflow.models.model import ModelInfo

ModelLogger = Callable[[], ModelInfo]
Artifacts = Mapping[str | Path, str | None]


class RunResult(TypedDict):
    """Identifiers needed to retrieve or register a completed logged model."""

    run_id: str
    experiment_id: str
    artifact_uri: str
    model_uri: str | None
    model_info: ModelInfo | None


def select_experiment(
    experiment_name: str, *,
    expected_artifact_location: str | None = None,
    tracking_uri: str | None = None,
) -> Experiment:
    """Select an existing active experiment; never create one implicitly.

    Pass the full workspace experiment name and, optionally, its approved
    artifact root. For Databricks, tracking_uri="databricks" selects the
    workspace backend. Return the Experiment, including its ID and location.
    """
    if mlflow.active_run() is not None or os.environ.get("MLFLOW_RUN_ID"):
        raise RuntimeError("End the existing MLflow run before selecting an experiment.")
    if tracking_uri is not None:
        mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None or experiment.lifecycle_stage != "active":
        raise ValueError(f"Active experiment not found: {experiment_name}")
    if (expected_artifact_location is not None
            and experiment.artifact_location.rstrip("/") != expected_artifact_location.rstrip("/")):
        raise ValueError("Experiment artifact location differs from the approved location.")
    # Select by ID, not by name: a typo must not create a new experiment.
    mlflow.set_experiment(experiment_id=experiment.experiment_id)
    return experiment


def _prepare_logging(
    metrics: Mapping[str, float] | None, artifacts: Artifacts | None,
) -> tuple[dict[str, float], list[tuple[Path, str | None]]]:
    """Check metrics and local artifact paths before writing to tracking."""
    values: dict[str, float] = {}
    for key, value in (metrics or {}).items():
        if (not isinstance(key, str) or not key or isinstance(value, bool)
                or not isinstance(value, Real) or not math.isfinite(float(value))):
            raise ValueError("Metric names must be nonempty strings and values finite real numbers.")
        values[key] = float(value)

    files: list[tuple[Path, str | None]] = []
    for local_path, destination in (artifacts or {}).items():
        path = Path(local_path)
        if not path.is_file() and not path.is_dir():
            raise FileNotFoundError(f"Artifact does not exist: {path}")
        if destination is not None:
            if (not isinstance(destination, str) or not destination
                    or "\\" in destination or PurePosixPath(destination).is_absolute()
                    or ".." in PurePosixPath(destination).parts):
                raise ValueError("Artifact destination must be a relative POSIX path or None.")
        files.append((path, destination))
    return values, files


def log_run_contents(
    *, params: Mapping[str, Any] | None = None,
    metrics: Mapping[str, float] | None = None,
    artifacts: Artifacts | None = None,
    tags: Mapping[str, str] | None = None,
    model_logger: ModelLogger | None = None,
) -> ModelInfo | None:
    """Log into the current active run without starting or ending it.

    Supply already-computed metrics, hyperparameters and approved local files
    or directories. Artifact mapping values are destination directories within
    the run, or None for its root. A model_logger callback saves exactly one
    model using the caller's MLflow flavor and returns its ModelInfo.

    Run-level metrics and required artifacts are logged before the callback.
    This also supports existing VBP workflows that register within log_model.
    The callback must not change the active run. Exceptions propagate; MLflow
    logging is not transactional, and earlier writes may remain on failure.
    """
    run = mlflow.active_run()
    if run is None:
        raise RuntimeError("No active MLflow run; use log_training_run or start_run first.")
    values, files = _prepare_logging(metrics, artifacts)
    if params:
        mlflow.log_params(dict(params), synchronous=True)
    if tags:
        mlflow.set_tags(dict(tags), synchronous=True)
    if values:
        mlflow.log_metrics(values, synchronous=True)
    for path, destination in files:
        if path.is_dir():
            mlflow.log_artifacts(str(path), artifact_path=destination)
        else:
            mlflow.log_artifact(str(path), artifact_path=destination)
    if model_logger is None:
        return None
    model_info = model_logger()
    current = mlflow.active_run()
    if current is None or current.info.run_id != run.info.run_id:
        raise RuntimeError("Model logger changed the active MLflow run.")
    if not isinstance(model_info, ModelInfo) or not model_info.model_uri:
        raise TypeError("model_logger must return the ModelInfo from MLflow log_model.")
    if model_info.run_id != run.info.run_id:
        raise ValueError("Logged model does not belong to the active run.")
    return model_info


def log_training_run(
    experiment_id: str, run_name: str, *,
    params: Mapping[str, Any] | None = None,
    metrics: Mapping[str, float] | None = None,
    artifacts: Artifacts | None = None,
    tags: Mapping[str, str] | None = None,
    model_logger: ModelLogger | None = None,
) -> RunResult:
    """Create one run, log completed results, then close it automatically.

    The caller supplies the ID of an existing experiment. No model training,
    experiment creation, registration or deployment is performed implicitly.
    Use log_run_contents instead if training already runs inside start_run.
    """
    if mlflow.active_run() is not None or os.environ.get("MLFLOW_RUN_ID"):
        raise RuntimeError("An MLflow run is active or configured for resume.")
    if not experiment_id or not run_name:
        raise ValueError("experiment_id and run_name are required.")
    if mlflow.get_experiment(experiment_id).lifecycle_stage != "active":
        raise ValueError("Experiment is not active.")
    _prepare_logging(metrics, artifacts)  # Fail early before creating a run.
    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name) as run:
        model_info = log_run_contents(params=params, metrics=metrics,
                                      artifacts=artifacts, tags=tags,
                                      model_logger=model_logger)
        return {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "artifact_uri": mlflow.get_artifact_uri(),
            "model_uri": model_info.model_uri if model_info else None,
            "model_info": model_info,
        }


def download_model(model_uri: str, *, destination: str | Path | None = None) -> Path:
    """Download an exact logged/registered model package from a trusted source.

    Return its local directory. No model is loaded or executed. If destination
    is supplied, it must be an existing writable directory. The caller owns
    retention/cleanup and must verify release provenance and checksums.
    """
    if not model_uri:
        raise ValueError("A model URI is required.")
    if destination is not None and not Path(destination).is_dir():
        raise ValueError("Download destination must be an existing directory.")
    path = Path(mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri, dst_path=str(destination) if destination is not None else None))
    if not path.is_dir() or not (path / "MLmodel").is_file():
        raise ValueError("The downloaded path is not a complete MLflow model package.")
    return path


def read_model_signature(package_dir: str | Path) -> ModelSignature:
    """Read the standard MLmodel signature without deserializing model weights."""
    model = Model.load(str(Path(package_dir) / "MLmodel"))
    if model.signature is None or model.signature.inputs is None:
        raise ValueError("Model has no input signature.")
    return model.signature


def register_model(model_uri: str, registered_name: str, *,
                   registry_uri: str = "databricks-uc") -> str:
    """Explicitly register an existing logged model and return its version URI.

    Registration is a real registry write, not approval or deployment.
    For Unity Catalog, use the approved catalog.schema.model name.
    """
    if not model_uri or not registered_name:
        raise ValueError("Model URI and registered name are required.")
    if registry_uri == "databricks-uc" and (
            len(registered_name.split(".")) != 3 or not all(registered_name.split("."))):
        raise ValueError("Unity Catalog requires catalog.schema.model.")
    mlflow.set_registry_uri(registry_uri)
    version = mlflow.register_model(model_uri=model_uri, name=registered_name)
    return f"models:/{registered_name}/{version.version}"


def get_run_summary(run_id: str) -> dict[str, Any]:
    """Read tracking information for a run without creating or modifying it."""
    run = mlflow.get_run(run_id)
    return {"run_id": run.info.run_id, "experiment_id": run.info.experiment_id,
            "status": run.info.status, "artifact_uri": run.info.artifact_uri,
            "params": dict(run.data.params), "metrics": dict(run.data.metrics),
            "tags": dict(run.data.tags)}
