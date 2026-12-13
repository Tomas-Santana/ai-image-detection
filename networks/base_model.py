import io
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from storage.default import get_storage_fs


CHECKPOINT_VERSION = 2


def _unwrapped(module: nn.Module) -> nn.Module:
    return module.module if isinstance(module, nn.DataParallel) else module


def _without_parallel_prefix(weights: Mapping[str, Any]) -> dict[str, Any]:
    return {name.removeprefix("module."): value for name, value in weights.items()}


def checkpoint_weights(payload: Any) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint must contain a mapping")
    for key in ("weights", "model", "state_dict"):
        candidate = payload.get(key)
        if isinstance(candidate, Mapping):
            return candidate
    if all(isinstance(key, str) for key in payload):
        return payload
    raise ValueError("checkpoint does not contain model weights")


def load_checkpoint_weights(
    module: nn.Module, payload: Any, *, strict: bool = True
) -> None:
    weights = _without_parallel_prefix(checkpoint_weights(payload))
    _unwrapped(module).load_state_dict(weights, strict=strict)


class CheckpointStore:
    def __init__(self, root: str, experiment: str, device: torch.device) -> None:
        self.root = root
        self.experiment = experiment
        self.device = device
        self.fs = get_storage_fs(root)
        self.directory = self.fs.join_path(root, experiment)

    def path_for(self, label: str | int) -> str:
        return self.fs.join_path(self.directory, f"model_epoch_{label}.pth")

    def save(
        self,
        label: str | int,
        module: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        step: int,
    ) -> str:
        payload = {
            "format_version": CHECKPOINT_VERSION,
            "weights": _unwrapped(module).state_dict(),
            "training": {
                "step": int(step),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
            },
        }
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        destination = self.path_for(label)
        self.fs.write_bytes(destination, buffer.getvalue())
        return destination

    def restore(
        self,
        source: str,
        module: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        *,
        restore_optimizer: bool = True,
    ) -> int:
        source_fs = get_storage_fs(source)
        payload = torch.load(
            io.BytesIO(source_fs.read_bytes(source)), map_location=self.device
        )
        load_checkpoint_weights(module, payload)

        step = 0
        optimizer_state = None
        if isinstance(payload, Mapping):
            training = payload.get("training")
            if isinstance(training, Mapping):
                step = int(training.get("step", 0))
                optimizer_state = training.get("optimizer")
            else:
                step = int(payload.get("total_steps", 0))
                optimizer_state = payload.get("optimizer")

        if restore_optimizer and optimizer is not None and optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.to(self.device)
        return step
