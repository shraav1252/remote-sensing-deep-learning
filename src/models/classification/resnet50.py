"""
ResNet50 Model
"""

from torchvision.models import (
    resnet50,
    ResNet50_Weights,
)


def build_resnet50(
    num_classes=10,
    pretrained=True,
):

    if pretrained:
        weights = ResNet50_Weights.DEFAULT
    else:
        weights = None

    model = resnet50(weights=weights)

    in_features = model.fc.in_features

    model.fc = __import__("torch").nn.Linear(
        in_features,
        num_classes,
    )

    return model