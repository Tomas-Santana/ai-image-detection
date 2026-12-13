import os
from dataclasses import dataclass
from typing import Any, Sized, cast

import numpy as np
import torch
from sklearn.metrics import accuracy_score, auc, average_precision_score, roc_curve
from tensorboardX import SummaryWriter
from tqdm import tqdm

from data.dataloader import get_loader
from earlystop import MaxMetricStopper
from networks.trainer import Trainer
from options.train_options import TrainOptions
from storage.default import is_azure_blob_url


@dataclass(frozen=True)
class EvaluationMetrics:
    accuracy: float
    roc_auc: float
    average_precision: float


def _dataset_size(loader: Any) -> int | None:
    try:
        return len(cast(Sized, loader.dataset))
    except TypeError:
        return None


def _tensorboard_root(checkpoints_dir: str, experiment_name: str) -> str:
    if is_azure_blob_url(checkpoints_dir):
        destination = os.path.join("checkpoints", experiment_name)
        print(f"TensorBoard logs will be stored locally at {destination}")
        return destination
    return os.path.join(checkpoints_dir, experiment_name)


def _google_sheets_reporter(options: TrainOptions) -> Any | None:
    if not options.save_results_to_google_sheets:
        return None
    from reporting.google_sheets_reporter import GoogleSheetsEpochReporter

    return GoogleSheetsEpochReporter(
        spreadsheet_id=options.google_sheets_spreadsheet_id,
        experiment_name=options.experiment_name,
        credentials_path=options.google_sheets_credentials_path or None,
    )


def _record_epoch(
    reporter: Any | None,
    epoch: int,
    training_loss: float,
    metrics: EvaluationMetrics,
    step: int,
) -> None:
    with open("evalacc.txt", "a", encoding="utf-8") as output:
        output.write(
            f"{epoch},{metrics.accuracy},{metrics.roc_auc},"
            f"{metrics.average_precision}\n"
        )
    if reporter is not None:
        reporter.append_epoch_result(
            epoch=epoch,
            train_loss=training_loss,
            accuracy=metrics.accuracy,
            roc_auc=metrics.roc_auc,
            average_precision=metrics.average_precision,
            total_steps=step,
        )


def train_epoch(
    trainer: Trainer,
    loader: Any,
    scaler: Any,
    writer: SummaryWriter,
    checkpoint_interval: int,
    epoch: int,
    epoch_count: int,
) -> float:
    trainer.train()
    cumulative_loss = 0.0
    batch_count = 0
    use_amp = trainer.device.type == "cuda"

    for batch in tqdm(loader, desc=f"Epoch {epoch + 1}/{epoch_count}"):
        source = batch[0].to(trainer.device)
        global_view = batch[1].to(trainer.device)
        labels = batch[2].to(trainer.device)
        image_sizes = batch[3].to(trainer.device)

        trainer.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            logits = trainer(source, global_view, image_sizes)
            loss = trainer.loss(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(trainer.optimizer)
        scaler.update()

        trainer.step += 1
        loss_value = float(loss.detach())
        cumulative_loss += loss_value
        batch_count += 1

        if trainer.step % checkpoint_interval == 0:
            writer.add_scalar("loss", loss_value, trainer.step)
            destination = trainer.save_checkpoint("latest")
            print(
                f"step {trainer.step}: loss={loss_value:.6f}; checkpoint={destination}"
            )

    if batch_count == 0:
        return float("nan")
    return cumulative_loss / batch_count


def evaluate(model: torch.nn.Module, loader: Any) -> EvaluationMetrics:
    model.eval()
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    labels: list[float] = []
    probabilities: list[float] = []

    with torch.no_grad():
        for batch in loader:
            source = batch[0].to(device)
            global_view = batch[1].to(device)
            target = batch[2].to(device)
            image_sizes = batch[3].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                logits = model(source, global_view, image_sizes)
            probabilities.extend(logits.sigmoid().flatten().tolist())
            labels.extend(target.flatten().tolist())

    truth = np.asarray(labels)
    scores = np.asarray(probabilities)
    accuracy = float(accuracy_score(truth, scores > 0.5))
    average_precision = (
        float(average_precision_score(truth, scores))
        if np.any(truth == 1)
        else float("nan")
    )
    if np.unique(truth).size >= 2:
        false_positive_rate, true_positive_rate, _ = roc_curve(truth, scores)
        roc_auc = float(auc(false_positive_rate, true_positive_rate))
    else:
        roc_auc = float("nan")
        print("ROC AUC is undefined because validation contains only one class")
    return EvaluationMetrics(accuracy, roc_auc, average_precision)


def save_checkpoint(trainer: Trainer, label: str | int) -> str:
    destination = trainer.save_checkpoint(label)
    print(f"saved checkpoint: {destination}")
    return destination


def run_training(options: TrainOptions) -> None:
    train_loader = get_loader(
        options.train_dataset_options,
        train=True,
        input_size=options.load_size,
        crop_size=options.crop_size,
    )
    validation_loader = get_loader(
        options.val_dataset_options,
        train=False,
        input_size=options.load_size,
        crop_size=options.crop_size,
    )
    train_size = _dataset_size(train_loader)
    validation_size = _dataset_size(validation_loader)
    print(f"training images: {train_size if train_size is not None else 'unknown'}")
    print(
        "validation images: "
        f"{validation_size if validation_size is not None else 'unknown'}"
    )

    trainer = Trainer(options)
    print(
        "trainable parameters: "
        f"{sum(p.numel() for p in trainer.parameters() if p.requires_grad)}"
    )
    scaler = torch.amp.GradScaler("cuda", enabled=trainer.device.type == "cuda")
    log_root = _tensorboard_root(options.checkpoints_dir, options.experiment_name)
    train_writer = SummaryWriter(os.path.join(log_root, "train"))
    validation_writer = SummaryWriter(os.path.join(log_root, "val"))
    reporter = _google_sheets_reporter(options)
    stopper = MaxMetricStopper(options.earlystop_epoch, min_gain=0.0001)

    try:
        for epoch in range(options.niter):
            mean_loss = train_epoch(
                trainer,
                train_loader,
                scaler,
                train_writer,
                options.checkpoint_freq,
                epoch,
                options.niter,
            )
            trainer.scheduler.step()
            if epoch % options.save_model_freq == 0:
                save_checkpoint(trainer, epoch)

            metrics = evaluate(trainer.model, validation_loader)
            validation_writer.add_scalar("accuracy", metrics.accuracy, trainer.step)
            validation_writer.add_scalar("roc_auc", metrics.roc_auc, trainer.step)
            validation_writer.add_scalar(
                "average_precision", metrics.average_precision, trainer.step
            )
            print(
                f"epoch {epoch}: train_loss={mean_loss:.6f}, "
                f"accuracy={metrics.accuracy:.6f}, roc_auc={metrics.roc_auc:.6f}, "
                f"average_precision={metrics.average_precision:.6f}"
            )
            _record_epoch(reporter, epoch, mean_loss, metrics, trainer.step)

            should_adjust = stopper.observe(
                metrics.accuracy, lambda: save_checkpoint(trainer, "best")
            )
            if should_adjust:
                if not trainer.lower_learning_rate():
                    print("early stopping: learning rate has reached its minimum")
                    break
                new_lr = min(
                    float(group["lr"]) for group in trainer.optimizer.param_groups
                )
                print(f"validation stalled; learning rate reduced to {new_lr:g}")
                stopper.reset_patience(min_gain=0.00005)
    finally:
        train_writer.close()
        validation_writer.close()


def main() -> None:
    run_training(TrainOptions().parse_args())


if __name__ == "__main__":
    main()
