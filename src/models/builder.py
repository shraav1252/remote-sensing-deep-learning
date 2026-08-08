"""
Model Builder

Central registry for all classification models.
"""

from src.models.classification.resnet18 import build_resnet18
from src.models.classification.resnet50 import build_resnet50
from src.models.classification.efficientnet_b0 import (
    build_efficientnet_b0,
)
from src.models.classification.convnext_tiny import (
    build_convnext_tiny,
)


def build_model(
    model_name: str,
    num_classes: int = 10,
    pretrained: bool = True,
):

    model_name = model_name.lower()

    if model_name == "resnet18":
        return build_resnet18(
            num_classes=num_classes,
            pretrained=pretrained,
        )

    elif model_name == "resnet50":
        return build_resnet50(
            num_classes=num_classes,
            pretrained=pretrained,
        )

    elif model_name == "efficientnet_b0":
        return build_efficientnet_b0(
            num_classes=num_classes,
            pretrained=pretrained,
        )

    elif model_name == "convnext_tiny":
         return build_convnext_tiny(
             num_classes=num_classes,
             pretrained=pretrained,
        )

    raise ValueError(f"Unsupported model: {model_name}")