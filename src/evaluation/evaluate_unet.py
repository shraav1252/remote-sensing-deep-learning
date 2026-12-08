
from pathlib import Path
import json

import torch

from src.datasets.sen2_lulc_segmentation import (
    get_segmentation_dataloaders,
)
from src.models.unet import UNet
from src.training.segmentation_loss import (
    CombinedSegmentationLoss,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = PROJECT_ROOT / "datasets" / "sen2_lulc"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "segmentation"
    / "best_unet_sen2_lulc.pth"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "benchmark"
    / "unet_test_results.json"
)

NUM_CLASSES = 7
BATCH_SIZE = 32
NUM_WORKERS = 0
IGNORE_INDEX = 255

CLASS_NAMES = [
    "Water",
    "Dense forest",
    "Built-up",
    "Agriculture",
    "Barren land",
    "Fallow land",
    "Sparse forest",
]

CLASS_WEIGHTS = [
    2.7733,
    2.4912,
    0.5475,
    0.2856,
    0.1107,
    0.0636,
    0.7281,
]


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("U-NET TEST SET EVALUATION")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_ROOT}"
        )

    # --------------------------------------------------
    # Load the saved checkpoint
    # --------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        raise KeyError(
            "Could not find model_state_dict or state_dict "
            "in the checkpoint. Inspect the checkpoint keys."
        )

    model = UNet(
        in_channels=3,
        num_classes=NUM_CLASSES,
        base_channels=32,
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'Unknown')}")
    print(
        "Checkpoint validation loss:",
        checkpoint.get("val_loss", "Not stored"),
    )

    # --------------------------------------------------
    # Load the held-out test set
    # --------------------------------------------------

    _, _, test_loader = get_segmentation_dataloaders(
        dataset_root=DATASET_ROOT,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    print(f"Test images: {len(test_loader.dataset)}")

    # --------------------------------------------------
    # Loss function
    # --------------------------------------------------

    criterion = CombinedSegmentationLoss(
        class_weights=CLASS_WEIGHTS,
        ce_weight=0.5,
        dice_weight=0.5,
        ignore_index=IGNORE_INDEX,
    ).to(device)

    # Confusion matrix: rows = true class, columns = predicted class
    confusion = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.int64,
        device=device,
    )

    total_loss = 0.0
    total_samples = 0

    # --------------------------------------------------
    # Evaluate
    # --------------------------------------------------

    with torch.inference_mode():
        for batch_index, (images, masks) in enumerate(test_loader):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, masks)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions = outputs.argmax(dim=1)

            # Exclude unclassified pixels from all metrics
            valid = masks != IGNORE_INDEX

            true_labels = masks[valid].long()
            predicted_labels = predictions[valid].long()

            # Guard against unexpected label values
            if (
                true_labels.numel() > 0
                and (
                    true_labels.min() < 0
                    or true_labels.max() >= NUM_CLASSES
                )
            ):
                raise ValueError(
                    "Unexpected target label found in test masks."
                )

            encoded = (
                true_labels * NUM_CLASSES + predicted_labels
            )

            confusion += torch.bincount(
                encoded,
                minlength=NUM_CLASSES * NUM_CLASSES,
            ).reshape(NUM_CLASSES, NUM_CLASSES)

            if (batch_index + 1) % 100 == 0:
                print(
                    f"Processed {batch_index + 1}/"
                    f"{len(test_loader)} batches"
                )

    # --------------------------------------------------
    # Calculate final metrics
    # --------------------------------------------------

    confusion_cpu = confusion.cpu()
    true_positives = confusion_cpu.diag().double()

    actual_counts = confusion_cpu.sum(dim=1).double()
    predicted_counts = confusion_cpu.sum(dim=0).double()

    union = actual_counts + predicted_counts - true_positives

    class_ious = []
    class_results = {}

    for class_id, class_name in enumerate(CLASS_NAMES):
        if union[class_id].item() > 0:
            iou = (
                true_positives[class_id] / union[class_id]
            ).item()
            class_ious.append(iou)
            class_results[class_name] = round(iou, 6)
        else:
            class_results[class_name] = None

    mean_iou = (
        sum(class_ious) / len(class_ious)
        if class_ious
        else 0.0
    )

    total_valid_pixels = actual_counts.sum().item()
    correct_pixels = true_positives.sum().item()

    pixel_accuracy = (
        correct_pixels / total_valid_pixels
        if total_valid_pixels > 0
        else 0.0
    )

    average_test_loss = (
        total_loss / total_samples
        if total_samples > 0
        else 0.0
    )

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(f"Test loss:       {average_test_loss:.6f}")
    print(f"Pixel accuracy:  {pixel_accuracy:.4%}")
    print(f"Mean IoU:        {mean_iou:.4%}")

    print("\nPer-class IoU:")
    for class_name, iou in class_results.items():
        if iou is None:
            print(f"{class_name:20s}: N/A (no pixels in union)")
        else:
            print(f"{class_name:20s}: {iou:.4%}")

    print("\nConfusion matrix (true rows, predicted columns):")
    print(confusion_cpu.numpy())

    # --------------------------------------------------
    # Save a separate results file
    # --------------------------------------------------

    results = {
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "test_samples": len(test_loader.dataset),
        "test_loss": round(average_test_loss, 6),
        "pixel_accuracy": round(pixel_accuracy, 6),
        "mean_iou": round(mean_iou, 6),
        "per_class_iou": class_results,
        "confusion_matrix": confusion_cpu.tolist(),
        "ignored_label": IGNORE_INDEX,
    }

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to:\n{RESULTS_PATH}")
    print("\nEvaluation complete. No training was performed.")


if __name__ == "__main__":
    main()
