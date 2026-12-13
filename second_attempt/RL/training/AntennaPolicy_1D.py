from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import environment.AntennaEnvironment
import environment.Simulation_bridge


class AntennaPolicy_1D(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.fc1 = nn.Linear(state_dim, 32)
        self.fc2 = nn.Linear(32, 32)
        self.mean_layer = nn.Linear(32, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        return self.mean_layer(x)

    def load_checkpoint(
        self,
        checkpoint_path: str | Path = "checkpoints/policy_trial_0.pt",
        device: str | torch.device = "cpu",
        optimizer: optim.Optimizer | None = None,
        for_training: bool = False,
    ) -> dict[str, Any]:
        """Load saved weights (and optional optimizer state) into this model instance."""
        target_device = torch.device(device)
        checkpoint = torch.load(
            Path(checkpoint_path),
            map_location=target_device,
            weights_only=True,
        )

        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )

        self.load_state_dict(state_dict)
        self.to(target_device)

        if for_training:
            self.train()
            if (
                optimizer is not None
                and isinstance(checkpoint, dict)
                and "optimizer_state_dict" in checkpoint
            ):
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        else:
            self.eval()

        return checkpoint if isinstance(checkpoint, dict) else {}

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path = "checkpoints/policy_trial_0.pt",
        state_dim: int | None = None,
        action_dim: int | None = None,
        device: str | torch.device = "cpu",
        optimizer: optim.Optimizer | None = None,
        for_training: bool = False,
    ) -> tuple["AntennaPolicy", dict[str, Any]]:
        """Instantiate AntennaPolicy from saved dimensions (or explicit args) and load weights."""
        target_device = torch.device(device)
        checkpoint = torch.load(
            Path(checkpoint_path),
            map_location=target_device,
            weights_only=True,
        )

        ckpt_dict = checkpoint if isinstance(checkpoint, dict) else {}
        inferred_state_dim = state_dim if state_dim is not None else ckpt_dict.get("state_dim")
        inferred_action_dim = action_dim if action_dim is not None else ckpt_dict.get("action_dim")

        if inferred_state_dim is None or inferred_action_dim is None:
            raise ValueError(
                "Provide state_dim and action_dim, or save 'state_dim' and 'action_dim' in the checkpoint."
            )

        model = cls(state_dim=int(inferred_state_dim), action_dim=int(inferred_action_dim))
        state_dict = ckpt_dict["model_state_dict"] if "model_state_dict" in ckpt_dict else checkpoint
        model.load_state_dict(state_dict)
        model.to(target_device)

        if for_training:
            model.train()
            if optimizer is not None and "optimizer_state_dict" in ckpt_dict:
                optimizer.load_state_dict(ckpt_dict["optimizer_state_dict"])
        else:
            model.eval()

        return model, ckpt_dict