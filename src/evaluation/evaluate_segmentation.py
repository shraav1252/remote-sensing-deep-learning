import torch

from src.utils.config import load_config
from src.utils.device import get_device
from src.models.unet import UNet
from src.datasets.deepglobe_segmentation import (
    get_segmentation_dataloaders,
)
from src.evaluation.segmentation_evaluator import (
    evaluate_segmentation,
)


def main():

    config = load_config(
        "unet.yaml"
    )

    device = get_device()

    print(
        f"\nUsing Device: {device}"
    )

    # --------------------------------------------------
    # Data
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
        "unet_balanced/"
        "checkpoints/"
        "best_model.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.to(device)

    print(
        f"\nLoaded best checkpoint "
        f"from Epoch "
        f"{checkpoint['epoch'] + 1}"
    )

    print(
        f"Validation Loss: "
        f"{checkpoint['metric']:.4f}"
    )

    # --------------------------------------------------
    # Evaluation
    # --------------------------------------------------

    results = evaluate_segmentation(
        model,
        test_loader,
        device,
        num_classes=7,
        ignore_index=6,
    )

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    print(
        "\n========== SEGMENTATION TEST RESULTS =========="
    )

    print(
        f"Pixel Accuracy : "
        f"{results['pixel_accuracy']:.4f}"
    )

    print(
        f"Mean IoU       : "
        f"{results['mean_iou']:.4f}"
    )

    print(
        f"Mean Dice      : "
        f"{results['mean_dice']:.4f}"
    )

    print(
        "\n---------- Per-Class IoU ----------"
    )

    for name, score in (
        results["per_class_iou"].items()
    ):

        print(
            f"{name:20s}: {score:.4f}"
        )

    print(
        "\n---------- Per-Class Dice ----------"
    )

    for name, score in (
        results["per_class_dice"].items()
    ):

        print(
            f"{name:20s}: {score:.4f}"
        )


if __name__ == "__main__":

    main()