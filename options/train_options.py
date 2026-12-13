from typing import Literal
from .base_options import BaseOptions
from .data_options import DatasetOptions


class TrainOptions(BaseOptions):
    model_path: str = ""  # Checkpoint to resume or fine-tune from.
    is_train: bool = True  # Whether options are being used for model training.
    earlystop_epoch: int = 5  # Evaluations allowed without metric improvement.
    continue_train: bool = False  # Resume model and training state from model_path.
    new_optim: bool = False  # Start with a fresh optimizer when resuming.
    checkpoint_freq: int = 5  # Training steps between latest-checkpoint writes.
    save_model_freq: int = 1  # Epochs between numbered checkpoint writes.
    niter: int = 10  # Total number of training epochs.
    lr: float = 0.0001  # Initial optimizer learning rate.
    weight_decay: float = 1e-3  # AdamW weight-decay coefficient.
    optim: Literal["sgd", "adam"] = "adam"  # Optimization algorithm.
    beta1: float = 0.9  # First-moment coefficient used by AdamW.
    unfreeze_last_layers: bool = False  # Fine-tune the final CLIP transformer blocks.
    train_split: str = "train"  # Dataset split used for optimization.
    val_split: str = "val"  # Dataset split used for epoch evaluation.
    results_dir: str = "./results"  # Destination for evaluation artifacts.
    save_results_to_google_sheets: bool = False  # Report epoch metrics to Sheets.
    google_sheets_spreadsheet_id: str = ""  # Destination spreadsheet identifier.
    google_sheets_credentials_path: str = ""  # Service-account JSON path.

    def process_args(self) -> None:
        super().process_args()
        if not self.models:
            raise ValueError("--models is required for training")
        if self.save_results_to_google_sheets:
            if not self.google_sheets_spreadsheet_id:
                raise ValueError(
                    "--google_sheets_spreadsheet_id is required when Google Sheets reporting is enabled"
                )
            if not self.experiment_name:
                raise ValueError(
                    "--experiment_name is required when Google Sheets reporting is enabled"
                )

    @property
    def train_dataset_options(self) -> DatasetOptions:
        return self.get_dataset_options(split=self.train_split)

    @property
    def val_dataset_options(self) -> DatasetOptions:
        return self.get_dataset_options(split=self.val_split)
