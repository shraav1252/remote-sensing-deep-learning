
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np

from src.datasets.sen2_lulc_segmentation import (
    get_segmentation_dataloaders,
)
from src.models.unet import UNet


ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = ROOT / "datasets" / "sen2_lulc"
CHECKPOINT = (
    ROOT / "checkpoints" / "segmentation"
    / "best_unet_sen2_lulc.pth"
)
OUTPUT_DIR = ROOT / "experiments" / "visualizations"

CLASS_NAMES = [
    "Water",
    "Dense forest",
    "Built-up",
    "Agriculture",
    "Barren land",
    "Fallow land",
    "Sparse forest",
]

# Fixed colors for consistent ground-truth/prediction comparison
COLORS = np.array([
    [ 31, 119, 180],  # Water
    [ 44, 160,  44],  # Dense forest
    [214,  39,  40],  # Built-up
    [255, 215,   0],  # Agriculture
    [160, 120,  80],  # Barren land
    [255, 127,  14],  # Fallow land
    [148, 103, 189],  # Sparse forest
    [ 80,  80,  80],  # Ignored pixels
], dtype=np.uint8)


def colorize(mask):
    mask = np.asarray(mask)
    result = np.zeros((*mask.shape, 3), dtype=np.uint8)

    for class_id in range(7):
        result[mask == class_id] = COLORS[class_id]

    result[mask == 255] = COLORS[7]
    return result


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict"),
    )

    if state_dict is None:
        raise KeyError("Model weights not found in checkpoint.")

    model = UNet(
        in_channels=3,
        num_classes=7,
        base_channels=32,
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    _, _, test_loader = get_segmentation_dataloaders(
        dataset_root=DATASET_ROOT,
        batch_size=4,
        num_workers=0,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images, masks = next(iter(test_loader))
    images = images.to(device)

    with torch.inference_mode():
        predictions = model(images).argmax(dim=1).cpu().numpy()

    images = images.cpu().numpy()
    masks = masks.numpy()

    count = len(images)
    fig, axes = plt.subplots(
        count, 3,
        figsize=(12, 4 * count),
        squeeze=False,
    )

    for i in range(count):
        # Convert CHW RGB tensor to HWC for display
        image = np.transpose(images[i], (1, 2, 0))
        image = np.clip(image, 0, 1)

        axes[i, 0].imshow(image)
        axes[i, 0].set_title("Original satellite image")

        axes[i, 1].imshow(colorize(masks[i]))
        axes[i, 1].set_title("Ground-truth mask")

        axes[i, 2].imshow(colorize(predictions[i]))
        axes[i, 2].set_title("U-Net prediction")

        for ax in axes[i]:
            ax.axis("off")

    legend_handles = [
        plt.Rectangle(
            (0, 0), 1, 1,
            color=COLORS[i] / 255.0,
            label=CLASS_NAMES[i],
        )
        for i in range(7)
    ]
    legend_handles.append(
        plt.Rectangle(
            (0, 0), 1, 1,
            color=COLORS[7] / 255.0,
            label="Ignored / unclassified",
        )
    )

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "U-Net Remote Sensing Segmentation Results",
        fontsize=15,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])

    output_path = OUTPUT_DIR / "unet_test_predictions.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'Unknown')}")
    print(f"Saved comparison image to:\n{output_path}")


if __name__ == "__main__":
    main()
