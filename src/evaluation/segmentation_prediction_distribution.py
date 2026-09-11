import torch
from collections import Counter

from src.utils.config import load_config
from src.utils.device import get_device
from src.models.unet import UNet
from src.datasets.deepglobe_segmentation import (
    get_segmentation_dataloaders,
)


CLASS_NAMES = [
    "urban_land",
    "agriculture_land",
    "rangeland",
    "forest_land",
    "water",
    "barren_land",
    "unknown",
]


def main():

    config = load_config("unet.yaml")

    device = get_device()

    print(f"\nUsing Device: {device}")

    # --------------------------------------------------
    # Test Data
    # --------------------------------------------------

    _, _, test_loader = (
        get_segmentation_dataloaders(
            batch_size=config["training"]["batch_size"],
            patch_size=config["dataset"]["patch_size"],
            patches_per_image=config["dataset"]["patches_per_image"],
            seed=config["seed"],
        )
    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = UNet(
        in_channels=config["model"]["in_channels"],
        num_classes=config["model"]["num_classes"],
        base_channels=config["model"].get(
            "base_channels",
            32,
        ),
    )

    checkpoint_path = (
        "experiments/"
        "unet/"
        "checkpoints/"
        "best_model.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    print(
        f"\nLoaded checkpoint from Epoch "
        f"{checkpoint['epoch'] + 1}"
    )

    # --------------------------------------------------
    # Counters
    # --------------------------------------------------

    ground_truth_counts = Counter()
    prediction_counts = Counter()

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------

    with torch.no_grad():

        for images, masks in test_loader:

            images = images.to(device)

            logits = model(images)

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            # Ground truth
            for class_index in range(7):

                count = (
                    masks == class_index
                ).sum().item()

                ground_truth_counts[
                    class_index
                ] += count

            # Predictions
            for class_index in range(7):

                count = (
                    predictions == class_index
                ).sum().item()

                prediction_counts[
                    class_index
                ] += count

    # --------------------------------------------------
    # Print Distribution
    # --------------------------------------------------

    print(
        "\n========== GROUND TRUTH DISTRIBUTION =========="
    )

    total_gt = sum(
        ground_truth_counts.values()
    )

    for class_index, name in enumerate(
        CLASS_NAMES
    ):

        count = ground_truth_counts[
            class_index
        ]

        percentage = (
            count / total_gt * 100
            if total_gt > 0
            else 0
        )

        print(
            f"{name:20s} "
            f"{count:12,} "
            f"{percentage:7.2f}%"
        )

    print(
        "\n========== PREDICTION DISTRIBUTION =========="
    )

    total_pred = sum(
        prediction_counts.values()
    )

    for class_index, name in enumerate(
        CLASS_NAMES
    ):

        count = prediction_counts[
            class_index
        ]

        percentage = (
            count / total_pred * 100
            if total_pred > 0
            else 0
        )

        print(
            f"{name:20s} "
            f"{count:12,} "
            f"{percentage:7.2f}%"
        )


if __name__ == "__main__":

    main()