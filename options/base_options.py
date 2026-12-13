from typing import Literal
from urllib.parse import urlsplit

import torch
from tap import Tap

from .data_options import DatasetOptions, Models


def _is_http_url(path: str) -> bool:
    return path.startswith(("https://", "http://"))


def _is_azure_blob_url(path: str) -> bool:
    return _is_http_url(path) and "blob.core.windows.net" in urlsplit(path).netloc


class BaseOptions(Tap):
    is_train: bool = True  # Whether options are being used for model training.
    gpu_ids: list[int] = [0]  # CUDA device indices; use -1 to force CPU execution.

    backbone: Literal["clip", "resnet"] = "clip"
    """Backbone identifier stored with the run."""
    variant: Literal["global+local", "global-only"] = "global+local"
    """Choose the complete detector or its global-only ablation."""

    models: list[Models] = []  # GenImage generator domains to load.
    dataroot: str = "./DATAROOT"  # Local, GCS, or Azure dataset root.
    jpeg_p: float = 0.1  # Probability of JPEG augmentation during training.
    blur_p: float = 0.1  # Probability of Gaussian-blur augmentation.
    hflip_p: float = 0.0  # Probability of horizontal flipping.
    invert_p: float = 0.0  # Probability of color inversion.
    blur_sigma: tuple[float, float] = (0.1, 2.0)  # Gaussian sigma sampling range.
    jpeg_qual: tuple[int, int] = (75, 95)  # JPEG quality sampling range.
    batch_size: int = 32  # Samples per data-loader batch.
    workers: int = 4  # Data-loader worker processes.
    gcp_project_name: str | None = None  # GCP project used to access GCS data.
    load_size: int = 256  # Side length of the high-resolution model input.
    crop_size: int = 224  # Side length of the global CLIP input.

    experiment_name: str = ""  # Run name used for checkpoints and logs.
    checkpoints_dir: str = "./checkpoints"  # Local or Azure checkpoint root.
    fs: Literal["local", "gcs", "azure"] = "local"  # Inferred storage backend.
    use_wds: bool = False  # Read datasets from WebDataset tar shards.
    wds_cache_in_ram: bool = False  # Cache decoded WebDataset samples in memory.

    def process_args(self) -> None:
        if self.gcp_project_name:
            self.fs = "gcs"
        elif _is_http_url(self.dataroot):
            self.fs = "azure"
        else:
            self.fs = "local"

        if self.fs == "local":
            remote_prefixes = ("gs://", "az://")
            if self.dataroot.startswith(
                remote_prefixes
            ) or self.checkpoints_dir.startswith(remote_prefixes):
                raise ValueError(
                    "cloud paths require the corresponding GCS or Azure configuration"
                )
        elif self.fs == "gcs":
            if not self.dataroot.startswith(
                "gs://"
            ) or not self.checkpoints_dir.startswith("gs://"):
                raise ValueError(
                    "GCS datasets and checkpoints must both use gs:// paths"
                )
        elif self.fs == "azure":
            if not _is_azure_blob_url(self.dataroot):
                raise ValueError("Azure datasets require a blob.core.windows.net URL")
            if self.checkpoints_dir.startswith(("gs://", "az://")):
                raise ValueError(
                    "Azure runs require checkpoints_dir to be a local path or an Azure Blob URL"
                )

        if _is_http_url(self.checkpoints_dir) and not _is_azure_blob_url(
            self.checkpoints_dir
        ):
            raise ValueError("HTTP checkpoint paths are supported only for Azure Blob")

        if self.gpu_ids == [-1] or not torch.cuda.is_available():
            self.gpu_ids = []
        else:
            torch.cuda.set_device(self.gpu_ids[0])

    def get_dataset_options(self, split: str = "train") -> DatasetOptions:
        return DatasetOptions(
            models=self.models,
            dataroot=self.dataroot,
            split=split,
            transforms={
                "jpeg": self.jpeg_p,
                "blur": self.blur_p,
                "hflip": self.hflip_p,
                "invert": self.invert_p,
            },
            blur_sigma=self.blur_sigma,
            jpeg_quality=self.jpeg_qual,
            batch_size=self.batch_size,
            workers=self.workers,
            gcp_project_name=self.gcp_project_name,
            use_wds=self.use_wds,
            wds_cache_in_ram=self.wds_cache_in_ram,
        )

    @property
    def dataset_options(self) -> DatasetOptions:
        return self.get_dataset_options()
