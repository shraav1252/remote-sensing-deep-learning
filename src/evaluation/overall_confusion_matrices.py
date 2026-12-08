from pathlib import Path

import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

from src.models.builder import build_model
from src.training.dataloader import get_dataloaders
from src.utils.config import load_config
from src.utils.device import get_device

from src.datasets.sen2_lulc_segmentation import (
    get_segmentation_dataloaders,
)
from src.models.unet import UNet


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLASSIFICATION_MODELS = [
    "resnet18",
    "resnet50",
    "convnext_tiny",
    "efficientnet_b0",
]

SEGMENTATION_CLASSES = [
    "Water",
    "Dense forest",
    "Built-up",
    "Agriculture",
    "Barren land",
    "Fallow land",
    "Sparse forest",
]

IGNORE_INDEX = 255
NUM_SEGMENTATION_CLASSES = 7


def get_classification_matrix(model_name, test_loader, device):
    """Calculate a confusion matrix for one classification model."""

    config = load_config(f"{model_name}.yaml")

    checkpoint_path = (
        PROJECT_ROOT
        / "experiments"
        / model_name
        / "checkpoints"
        / "best_model.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}"
        )

    model = build_model(
        model_name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=False,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    actual = []
    predicted = []

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            actual.extend(labels.cpu().tolist())
            predicted.extend(predictions.cpu().tolist())

    class_names = test_loader.dataset.classes

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(class_names))),
    )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return matrix, class_names


def get_segmentation_matrix(device):
    """Calculate a pixel-level U-Net confusion matrix."""

    dataset_root = PROJECT_ROOT / "datasets" / "sen2_lulc"

    checkpoint_path = (
        PROJECT_ROOT
        / "checkpoints"
        / "segmentation"
        / "best_unet_sen2_lulc.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        raise KeyError(
            "Could not find model_state_dict or state_dict."
        )

    model = UNet(
        in_channels=3,
        num_classes=NUM_SEGMENTATION_CLASSES,
        base_channels=32,
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    _, _, test_loader = get_segmentation_dataloaders(
        dataset_root=dataset_root,
        batch_size=32,
        num_workers=0,
    )

    matrix = torch.zeros(
        NUM_SEGMENTATION_CLASSES,
        NUM_SEGMENTATION_CLASSES,
        dtype=torch.int64,
        device=device,
    )

    with torch.inference_mode():
        for batch_index, (images, masks) in enumerate(test_loader):
            images = images.to(device)
            masks = masks.to(device).long()

            predictions = model(images).argmax(dim=1)

            # Ignore unclassified pixels.
            valid = masks != IGNORE_INDEX

            true_labels = masks[valid]
            predicted_labels = predictions[valid]

            if true_labels.numel() == 0:
                continue

            if (
                true_labels.min() < 0
                or true_labels.max() >= NUM_SEGMENTATION_CLASSES
            ):
                raise ValueError("Unexpected segmentation label.")

            encoded = (
                true_labels * NUM_SEGMENTATION_CLASSES
                + predicted_labels
            )

            matrix += torch.bincount(
                encoded,
                minlength=NUM_SEGMENTATION_CLASSES ** 2,
            ).reshape(
                NUM_SEGMENTATION_CLASSES,
                NUM_SEGMENTATION_CLASSES,
            )

            if (batch_index + 1) % 100 == 0:
                print(
                    f"U-Net: processed "
                    f"{batch_index + 1}/{len(test_loader)} batches"
                )

    del model

    return matrix.cpu().numpy(), SEGMENTATION_CLASSES


def main():
    device = get_device()

    print(f"Using device: {device}")

    # Use the same EuroSAT test loader for all four models.
    _, _, classification_test_loader = get_dataloaders(
        batch_size=32
    )

    matrices = []

    for model_name in CLASSIFICATION_MODELS:
        print(f"Evaluating {model_name}...")

        matrix, class_names = get_classification_matrix(
            model_name,
            classification_test_loader,
            device,
        )

        matrices.append(
            (model_name, matrix, class_names)
        )

        print(f"{model_name}: confusion matrix calculated.")

    print("Evaluating U-Net segmentation...")

    segmentation_matrix, segmentation_names = (
        get_segmentation_matrix(device)
    )

    matrices.append(
        ("U-Net Segmentation", segmentation_matrix, segmentation_names)
    )

    # Create one figure containing five separate matrices.
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(24, 15),
    )

    axes = axes.flatten()

    for index, (title, matrix, class_names) in enumerate(matrices):
        # Normalize each row to show percentages.
        row_totals = matrix.sum(axis=1, keepdims=True)

        percentages = (
            matrix.astype(float)
            / row_totals.clip(min=1)
            * 100
        )

        annotations = [
            [
                f"{matrix[row, col]}\n({percentages[row, col]:.1f}%)"
                for col in range(matrix.shape[1])
            ]
            for row in range(matrix.shape[0])
        ]

        sns.heatmap(
            percentages,
            annot=annotations,
            fmt="",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axes[index],
            cbar=True,
            annot_kws={"size": 7},
        )

        axes[index].set_title(title, fontsize=13)
        axes[index].set_xlabel("Predicted class")
        axes[index].set_ylabel("Actual class")
        axes[index].tick_params(axis="x", labelrotation=45)
        axes[index].tick_params(axis="y", labelrotation=0)

    # Hide the unused sixth panel.
    axes[5].axis("off")

    fig.suptitle(
        "Overall Confusion Matrices: Remote Sensing Project",
        fontsize=18,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    output_dir = PROJECT_ROOT / "experiments" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "overall_confusion_matrices.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    print("\nAll confusion matrices generated successfully!")
    print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    main()

