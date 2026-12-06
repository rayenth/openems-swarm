from pathlib import Path
from typing import Any
import torch


def save_model_locally(
    model: torch.nn.Module,
    save_dir: str | Path = "checkpoints",
    filename: str = "policy_trial_0.pt",
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save CPU weights (and optional optimizer state or run info) to a local .pt file."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    checkpoint: dict[str, Any] = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        checkpoint.update(extra)

    torch.save(checkpoint, out_path)
    return out_path