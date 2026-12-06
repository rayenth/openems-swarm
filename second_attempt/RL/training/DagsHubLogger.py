from typing import Any

import dagshub
import mlflow
import mlflow.pytorch
import torch
import mlflow
import os




def connect_dagshub(
    repo_owner: str,
    repo_name: str,
    experiment_name: str = "openems-patch-antenna",
    token: str | None = None,
    username: str | None = None,
) -> None:
    """Connect MLflow to DagsHub using a token (or cached/env credentials) and select the experiment."""
    resolved_token = (
        token
        or os.environ.get("DAGSHUB_TOKEN")
        or os.environ.get("MLFLOW_TRACKING_PASSWORD")
    )
    resolved_user = username or os.environ.get("MLFLOW_TRACKING_USERNAME") or repo_owner

    if resolved_token:
        os.environ["MLFLOW_TRACKING_USERNAME"] = resolved_user
        os.environ["MLFLOW_TRACKING_PASSWORD"] = resolved_token

    tracking_uri = f"https://dagshub.com/{repo_owner}/{repo_name}.mlflow"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    try:
        dagshub.init(repo_owner=repo_owner, repo_name=repo_name, mlflow=True)
    except Exception:
        # In headless/token-only environments, MLflow tracking URI + basic auth env vars still work
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(experiment_name)


def save_episode(
    episode: int,
    episode_reward: float,
    steps_used: int,
    f0: float | None = None,
    min_s11: float | None = None,
    bandwidth_10db: float | None = None,
    length: float | None = None,
    width: float | None = None,
    substrate_height: float | None = None,
    target_f0: float | None = None,
    loss: float | None = None,
    failed_sims: int = 0,
) -> None:
    """Log per-episode RL and antenna metrics at step=episode."""
    metrics: dict[str, float] = {
        "episode_reward": float(episode_reward),
        "steps_used": float(steps_used),
        "failed_sims": float(failed_sims),
    }

    if loss is not None:
        metrics["loss"] = float(loss)

    if f0 is not None:
        metrics["f0"] = float(f0)
        if target_f0 is not None:
            metrics["f0_error_mhz"] = abs(float(f0) - float(target_f0)) / 1e6

    if min_s11 is not None:
        metrics["min_s11"] = float(min_s11)

    if bandwidth_10db is not None:
        metrics["bandwidth_10db"] = float(bandwidth_10db)

    if length is not None:
        metrics["length"] = float(length)

    if width is not None:
        metrics["width"] = float(width)

    if substrate_height is not None:
        metrics["substrate_height"] = float(substrate_height)

    mlflow.log_metrics(metrics, step=episode)


def save_run(
    params: dict[str, Any] | None = None,
    summary_metrics: dict[str, float | int] | None = None,
    tags: dict[str, str] | None = None,
) -> None:
    """Log run configuration parameters, tags, and run-level summary metrics."""
    if params:
        mlflow.log_params(params)

    if tags:
        mlflow.set_tags(tags)

    if summary_metrics:
        clean_summary = {
            k: float(v) for k, v in summary_metrics.items() if v is not None
        }
        if clean_summary:
            mlflow.log_metrics(clean_summary)


def save_model(
    model: torch.nn.Module,
    model_name: str = "policy_model",
    serialization_format: str = "pickle",
    registered_model_name: str | None = None,
) -> None:
    """Save the PyTorch policy model using standard PyTorch serialization."""
    kwargs: dict[str, Any] = {
        "serialization_format": serialization_format,
    }
    if registered_model_name:
        kwargs["registered_model_name"] = registered_model_name

    try:
        mlflow.pytorch.log_model(model, name=model_name, **kwargs)
    except TypeError:
        mlflow.pytorch.log_model(model, artifact_path=model_name, **kwargs)