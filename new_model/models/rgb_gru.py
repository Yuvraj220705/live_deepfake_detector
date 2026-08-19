"""
RGB + EfficientNetB0 + GRU Baseline Model for Deepfake Detection.

Architecture:
1. Input: (B, 20, 3, 224, 224) — 20-frame RGB face crops.
2. Spatial Feature Extractor: Pretrained EfficientNetB0 (shared weights across frames).
   - Global Average Pooling produces a 1280-dim feature vector per frame.
3. Temporal Aggregator: 1-layer GRU (hidden_size=128).
4. Classifier Head: Dropout(0.30) -> Dense(64, ReLU) -> Dropout(0.30) -> Dense(1, Sigmoid).

Output: (B, 1) scalar deepfake probability in range [0, 1].
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import EfficientNet_B0_Weights


class RGBEfficientNetGRU(nn.Module):
    """
    Spatiotemporal Baseline Model combining EfficientNetB0 feature extraction with GRU sequence modeling.
    """

    def __init__(
        self,
        seq_length: int = 20,
        feature_dim: int = 1280,
        hidden_dim: int = 128,
        dense_dim: int = 64,
        dropout_rate: float = 0.30,
        freeze_backbone: bool = True,
    ):
        """
        Args:
            seq_length: Number of input frames per sequence (default 20).
            feature_dim: Output dimension of spatial backbone (default 1280 for EfficientNetB0).
            hidden_dim: Hidden dimension of GRU layer (default 128).
            dense_dim: Units in intermediate dense layer (default 64).
            dropout_rate: Regularization dropout probability (default 0.30).
            freeze_backbone: If True, freezes all parameters in the EfficientNetB0 backbone.
        """
        super().__init__()
        self.seq_length = seq_length
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.dense_dim = dense_dim
        self.dropout_rate = dropout_rate
        self.freeze_backbone = freeze_backbone

        # 1. Spatial Backbone (EfficientNetB0)
        efficientnet = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        # Remove classifier head; Identity preserves 1280-dim pooled features
        efficientnet.classifier = nn.Identity()
        self.backbone = efficientnet

        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 2. Temporal Aggregator (GRU)
        self.gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        # 3. Classifier Head
        self.dropout1 = nn.Dropout(p=self.dropout_rate)
        self.fc1 = nn.Linear(self.hidden_dim, self.dense_dim)
        self.relu = nn.ReLU()
        self.dropout2 = nn.Dropout(p=self.dropout_rate)
        self.fc2 = nn.Linear(self.dense_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def set_backbone_frozen(self, freeze: bool):
        """Configurably freeze or unfreeze the backbone parameters."""
        self.freeze_backbone = freeze
        for param in self.backbone.parameters():
            param.requires_grad = not freeze

    def forward(self, x: torch.Tensor, return_logits: bool = False) -> torch.Tensor:
        """
        Forward pass for RGB sequence input.

        Args:
            x: Input tensor of shape (B, 20, 3, 224, 224).
            return_logits: If True, returns raw unscaled logits for BCEWithLogitsLoss.
                           If False, returns Sigmoid probabilities in range [0, 1].

        Returns:
            Output tensor of shape (B, 1).
        """
        if x.dim() != 5:
            raise ValueError(f"Expected 5D input tensor (B, T, C, H, W), got shape {x.shape}")

        b, t, c, h, w = x.shape
        if t != self.seq_length:
            raise ValueError(f"Expected sequence length {self.seq_length}, got {t}")

        # Flatten (B, T, C, H, W) -> (B * T, C, H, W) for shared-weight CNN processing
        x_flat = x.view(b * t, c, h, w)

        # Extract spatial features: (B * T, 1280)
        spatial_features = self.backbone(x_flat)

        # Reshape back to temporal sequence: (B, T, 1280)
        spatial_seq = spatial_features.view(b, t, self.feature_dim)

        # Temporal modeling through GRU: (B, T, 128)
        gru_out, _ = self.gru(spatial_seq)

        # Select final timestep feature vector: (B, 128)
        last_timestep = gru_out[:, -1, :]

        # Classification Head
        out = self.dropout1(last_timestep)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout2(out)
        logits = self.fc2(out)

        if return_logits:
            return logits

        return self.sigmoid(logits)

    def get_parameter_counts(self) -> dict[str, int]:
        """Calculates total, trainable, and frozen parameter counts."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": frozen_params,
        }
