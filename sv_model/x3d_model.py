
"""
X3D Model for Violence Detection

X3D architecture for binary video classification:
0 = Non-Violence
1 = Violence
"""

import torch
import torch.nn as nn
import logging
from typing import Dict

try:
    import pytorchvideo
    from pytorchvideo.models.hub import x3d_m

    PYTORCHVIDEO_AVAILABLE = True

except ImportError:
    PYTORCHVIDEO_AVAILABLE = False


logger = logging.getLogger(__name__)


class ViolenceX3D(nn.Module):

    def __init__(
        self,
        model_name: str = "x3d_m",
        num_classes: int = 2,
        pretrained: bool = False,
        dropout: float = 0.5
    ):
        super().__init__()

        self.model_name = model_name
        self.num_classes = num_classes

        if not PYTORCHVIDEO_AVAILABLE:
            raise ImportError(
                "pytorchvideo is not installed. "
                "Install it using: pip install pytorchvideo"
            )

        # Normalize model name
        if model_name == "x3d":
            model_name = "x3d_m"

        if model_name != "x3d_m":
            raise ValueError(
                "This implementation currently supports x3d_m only."
            )

        try:
            logger.info("Creating local X3D-M architecture...")

            # Load architecture locally without downloading pretrained weights
            self.backbone = x3d_m(pretrained=False)

            logger.info("X3D-M architecture created successfully.")

        except Exception as e:
            logger.error("Failed to create X3D-M: %s", e)
            raise

        # Get original classifier input features
        original_proj = self.backbone.blocks[-1].proj

        if not isinstance(original_proj, nn.Linear):
            raise TypeError(
                "Unexpected X3D-M classifier structure: "
                f"{type(original_proj).__name__}"
            )

        in_features = original_proj.in_features

        # Replace classifier with Dropout + Linear.
        # This matches checkpoint keys:
        # backbone.blocks.5.proj.1.weight
        # backbone.blocks.5.proj.1.bias
        self.backbone.blocks[-1].proj = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

        logger.info(
            "X3D model initialized: %s, in_features=%d, "
            "num_classes=%d, pretrained=%s",
            model_name,
            in_features,
            num_classes,
            pretrained
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input shape: (B, C, T, H, W)
        Output shape: (B, num_classes)
        """
        return self.backbone(x)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before the final classification layer.
        """

        for block in self.backbone.blocks[:-1]:
            x = block(x)

        last_block = self.backbone.blocks[-1]

        if hasattr(last_block, "pool"):
            x = last_block.pool(x)

        x = x.flatten(1)

        return x

    def freeze_backbone(self, freeze: bool = True) -> None:
        """
        Freeze or unfreeze the backbone.
        """

        for param in self.backbone.parameters():
            param.requires_grad = not freeze

        # Keep classification head trainable
        for param in self.backbone.blocks[-1].proj.parameters():
            param.requires_grad = True

        status = "frozen" if freeze else "unfrozen"

        logger.info(
            "Backbone %s; classification head remains trainable.",
            status
        )

    def get_num_parameters(self) -> Dict[str, int]:
        """
        Return total, trainable and frozen parameter counts.
        """

        total_params = sum(
            p.numel() for p in self.parameters()
        )

        trainable_params = sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )

        frozen_params = total_params - trainable_params

        return {
            "total": total_params,
            "trainable": trainable_params,
            "frozen": frozen_params
        }


def create_x3d_model(
    model_name: str = "x3d_m",
    num_classes: int = 2,
    pretrained: bool = False,
    dropout: float = 0.5
) -> ViolenceX3D:

    return ViolenceX3D(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout
    )

