from .base_options import BaseOptions
from .data_options import DatasetOptions


class TestOptions(BaseOptions):
    model_path: str = ""  # Checkpoint used for evaluation.
    is_train: bool = False  # Whether options are being used for model training.
    test_split: str = "val"  # Dataset split to evaluate.
    results_dir: str = "./results"  # Destination for result CSV files.
    blur_only: bool = False  # Limit robustness evaluation to blur cases.
    no_resize: bool = False  # Compatibility flag for evaluation scripts.
    no_crop: bool = False  # Compatibility flag for evaluation scripts.
    eval: bool = True  # Put the detector in evaluation mode.

    def process_args(self) -> None:
        super().process_args()
        if not self.model_path:
            raise ValueError("--model_path must be provided for testing")

    @property
    def test_dataset_options(self) -> DatasetOptions:
        return self.get_dataset_options(split=self.test_split)
