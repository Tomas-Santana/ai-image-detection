import torch
import torch.nn as nn

from networks.base_model import CheckpointStore
from networks.cliff import CLIFF, CLIFFGlobalOnly
from options.train_options import TrainOptions


class Trainer(nn.Module):
    def __init__(self, options: TrainOptions) -> None:
        super().__init__()
        self.options = options
        self.device = (
            torch.device(f"cuda:{options.gpu_ids[0]}")
            if options.gpu_ids
            else torch.device("cpu")
        )
        architecture = CLIFF if options.variant == "global+local" else CLIFFGlobalOnly
        detector = architecture(partial_unfreeze=options.unfreeze_last_layers)
        detector.to(self.device)
        self.model: nn.Module = (
            nn.DataParallel(detector) if torch.cuda.device_count() > 1 else detector
        )

        if options.optim == "adam":
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=options.lr,
                betas=(options.beta1, 0.999),
                weight_decay=options.weight_decay,
            )
        elif options.optim == "sgd":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=options.lr)
        else:
            raise ValueError("optim must be either 'adam' or 'sgd'")

        self.loss_function = nn.BCEWithLogitsLoss()
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=options.niter, eta_min=1e-6
        )
        self.checkpoints = CheckpointStore(
            options.checkpoints_dir, options.experiment_name, self.device
        )
        self.step = 0

        if options.continue_train:
            self.step = self.checkpoints.restore(
                options.model_path,
                self.model,
                self.optimizer,
                restore_optimizer=not options.new_optim,
            )
            if options.new_optim:
                self._set_learning_rate(options.lr)

    def forward(
        self,
        source_images: torch.Tensor,
        global_images: torch.Tensor,
        image_sizes: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(source_images, global_images, image_sizes)

    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.loss_function(logits.squeeze(1), labels.float())

    def save_checkpoint(self, label: str | int) -> str:
        return self.checkpoints.save(label, self.model, self.optimizer, self.step)

    def _set_learning_rate(self, value: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = value

    def lower_learning_rate(self, floor: float = 1e-6) -> bool:
        current = min(float(group["lr"]) for group in self.optimizer.param_groups)
        if current <= floor:
            return False
        self._set_learning_rate(max(floor, current / 2))
        return True
