from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class WindowSpec:
    feature_extent: int
    image_extent: int
    proposals: int = 3


def _activation_scores(features: torch.Tensor, extent: int) -> torch.Tensor:
    pooled_channels = F.avg_pool2d(features, kernel_size=extent, stride=1)
    return pooled_channels.sum(dim=1, keepdim=True)


def _select_with_neighborhood_suppression(
    scores: torch.Tensor, proposal_count: int, radius: int
) -> list[torch.Tensor]:
    remaining = scores.clone()
    width = scores.shape[-1]
    selected: list[torch.Tensor] = []

    for _ in range(proposal_count):
        peak_values, flat_indices = remaining.flatten(1).max(dim=1)
        locations = torch.stack(
            (
                flat_indices.div(width, rounding_mode="floor"),
                flat_indices.remainder(width),
            ),
            dim=1,
        )
        selected.append(locations)

        neighborhood_peaks = F.max_pool2d(
            remaining,
            kernel_size=2 * radius + 1,
            stride=1,
            padding=radius,
        )
        outside_peak_neighborhoods = neighborhood_peaks.ne(
            peak_values[:, None, None, None]
        )
        remaining = remaining * outside_peak_neighborhoods

    return selected


def _coordinates_on_source_image(
    feature_locations: torch.Tensor,
    feature_extent: int,
    feature_shape: tuple[int, int],
    image_sizes: torch.Tensor,
    image_extent: int,
) -> torch.Tensor:
    grid_size = feature_locations.new_tensor(feature_shape)
    relative_center = (2 * feature_locations + feature_extent).to(torch.float32) / (
        2 * grid_size
    )

    integer_sizes = image_sizes.long()
    short_side = integer_sizes.min(dim=1, keepdim=True).values
    centered_crop_offset = (integer_sizes - short_side) // 2
    center = (centered_crop_offset + short_side * relative_center).long()

    start = center - image_extent // 2
    end = center + image_extent // 2 + image_extent % 2

    shift_from_low_edge = (-start).clamp_min(0)
    start = start + shift_from_low_edge
    end = end + shift_from_low_edge

    shift_from_high_edge = (end - integer_sizes).clamp_min(0)
    start = (start - shift_from_high_edge).clamp_min(0)
    end = end - shift_from_high_edge
    return torch.cat((start, end), dim=1)


class InformativeRegionSelector:
    def __init__(
        self,
        specifications: tuple[WindowSpec, ...],
        suppression_radius: int = 2,
    ) -> None:
        self.specifications = specifications
        self.suppression_radius = suppression_radius

    def select(
        self, features: torch.Tensor, image_sizes: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if features.ndim != 4:
            raise ValueError(
                "features must have shape [batch, channels, height, width]"
            )
        if image_sizes.shape != (features.shape[0], 2):
            raise ValueError("image_sizes must have shape [batch, 2]")

        feature_shape = (features.shape[-2], features.shape[-1])
        image_boxes: list[torch.Tensor] = []
        all_feature_locations: list[torch.Tensor] = []

        with torch.no_grad():
            for specification in self.specifications:
                scores = _activation_scores(
                    features.detach(), specification.feature_extent
                )
                locations = _select_with_neighborhood_suppression(
                    scores,
                    specification.proposals,
                    self.suppression_radius,
                )
                for location in locations:
                    all_feature_locations.append(location)
                    image_boxes.append(
                        _coordinates_on_source_image(
                            location,
                            specification.feature_extent,
                            feature_shape,
                            image_sizes,
                            specification.image_extent,
                        )
                    )

        return torch.stack(image_boxes, dim=1), all_feature_locations


class COOI:
    def __init__(self) -> None:
        self._selector = InformativeRegionSelector(
            (WindowSpec(3, 224), WindowSpec(2, 112))
        )

    def get_coordinates(
        self, fm: torch.Tensor, scale: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self._selector.select(fm, scale)


class ViTCOOI:
    def __init__(self) -> None:
        self._selector = InformativeRegionSelector(
            (WindowSpec(6, 224), WindowSpec(4, 112))
        )

    def get_coordinates(
        self, fm: torch.Tensor, scale: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self._selector.select(fm, scale)
