import torch
import torch.nn as nn


class ViTLevelFusion(nn.Module):
    def __init__(self, mid_dim: int = 256):
        super(ViTLevelFusion, self).__init__()
        self.mid_dim = mid_dim
        self.project = nn.Linear(768 * 3, mid_dim)
        self.spatial_pos_embed = nn.Parameter(torch.randn(1, 196, mid_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=mid_dim,
            nhead=4,
            dim_feedforward=mid_dim,
            dropout=0.3,
            activation="relu",
            batch_first=True,
        )
        self.mha_list = nn.TransformerEncoder(encoder_layer, num_layers=3)

    def forward(
        self, early: torch.Tensor, mid: torch.Tensor, late: torch.Tensor
    ) -> torch.Tensor:
        batch_size, channels, height, width = early.shape
        fused_levels = torch.cat((early, mid, late), dim=1)
        spatial_tokens = fused_levels.view(batch_size, channels * 3, -1).transpose(1, 2)
        spatial_tokens = self.project(spatial_tokens)
        spatial_tokens = self.mha_list(spatial_tokens + self.spatial_pos_embed)
        return spatial_tokens.transpose(1, 2).reshape(
            batch_size, self.mid_dim, height, width
        )
