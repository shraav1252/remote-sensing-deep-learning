import json
from pathlib import Path

import torch
import torch.optim as optim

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

DATASET_ROOT = "datasets/sen2_lulc"

BATCH_SIZE = 32
NUM_WORKERS = 0

NUM_CLASSES = 7
IN_CHANNELS = 3
BASE_CHANNELS = 32

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

NUM_EPOCHS = 30

CE_WEIGHT = 0.5
DICE_WEIGHT = 0.5

PATIENCE = 7

CHECKPOINT_DIR = Path(
    "checkpoints/segmentation"
)

HISTORY_PATH = (
    CHECKPOINT_DIR
    / "training_history.json"
)

BEST_MODEL_PATH = (
    CHECKPOINT_DIR
    / "best_unet_sen2_lulc.pth"
)


# --------------------------------------------------
# Device
# --------------------------------------------------

def get_device():

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print(
            f"Using GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    else:

        device = torch.device("cpu")

        print("Using CPU")

    return device


# --------------------------------------------------
# Calculate segmentation metrics
# --------------------------------------------------

def calculate_metrics(
    predictions,
    targets,
    num_classes,
):

    
    predictions = outputs.argmax(dim=1)

    # Exclude unclassified pixels (label 255)
    valid_mask = masks != 255

    total_correct += (
        (predictions == masks) & valid_mask
    ).sum().item()

    total_pixels += valid_mask.sum().item()

    for class_id in range(NUM_CLASSES):
        prediction_class = (
                (predictions == class_id) & valid_mask
        )

        target_class = (
            (masks == class_id) & valid_mask
     )

        intersection[class_id] += (
            prediction_class & target_class
        ).sum()

        union[class_id] += (
            prediction_class | target_class
        ).sum()

    pixel_accuracy = (
        correct_pixels
        / total_pixels
    )

    ious = []

    for class_id in range(num_classes):

        prediction_class = (
            predictions == class_id
        )

        target_class = (
            targets == class_id
        )

        intersection = (
            prediction_class
            & target_class
        ).sum().item()

        union = (
            prediction_class
            | target_class
        ).sum().item()

        if union == 0:

            continue

        iou = (
            intersection
            / union
        )

        ious.append(iou)

    if len(ious) > 0:

        mean_iou = sum(ious) / len(ious)

    else:

        mean_iou = 0.0

    return pixel_accuracy, mean_iou


# --------------------------------------------------
# Training epoch
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):

    model.train()

    running_loss = 0.0
    total_samples = 0

    for images, masks in loader:

        images = images.to(
            device,
            non_blocking=True,
        )

        masks = masks.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = model(images)

        loss = criterion(
            outputs,
            masks,
        )

        loss.backward()

        optimizer.step()

        batch_size = (
            images.size(0)
        )

        running_loss += (
            loss.item()
            * batch_size
        )

        total_samples += batch_size

    epoch_loss = (
        running_loss
        / total_samples
    )

    return epoch_loss


# --------------------------------------------------
# Validation epoch
# --------------------------------------------------


def validate_one_epoch(
    model,
    loader,
    criterion,
    device,
):
    model.eval()

    running_loss = 0.0
    total_samples = 0

    total_correct = 0
    total_pixels = 0

    intersection = torch.zeros(
        NUM_CLASSES,
        dtype=torch.float64,
        device=device,
    )

    union = torch.zeros(
        NUM_CLASSES,
        dtype=torch.float64,
        device=device,
    )

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(
                device,
                non_blocking=True,
            )
            masks = masks.to(
                device,
                non_blocking=True,
            )

            outputs = model(images)

            loss = criterion(outputs, masks)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions = outputs.argmax(dim=1)

            # Exclude unclassified pixels from metrics
            valid_mask = masks != 255

            total_correct += (
                (predictions == masks) & valid_mask
            ).sum().item()

            total_pixels += valid_mask.sum().item()

            for class_id in range(NUM_CLASSES):
                prediction_class = (
                    (predictions == class_id) & valid_mask
                )
                target_class = masks == class_id

                intersection[class_id] += (
                    prediction_class & target_class
                ).sum()

                union[class_id] += (
                    prediction_class | target_class
                ).sum()

    epoch_loss = running_loss / total_samples

    pixel_accuracy = (
        total_correct / total_pixels
        if total_pixels > 0 else 0.0
    )

    valid_ious = []

    for class_id in range(NUM_CLASSES):
        if union[class_id].item() > 0:
            class_iou = (
                intersection[class_id] / union[class_id]
            ).item()
            valid_ious.append(class_iou)

    mean_iou = (
        sum(valid_ious) / len(valid_ious)
        if valid_ious else 0.0
    )

    return epoch_loss, pixel_accuracy, mean_iou

# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("=" * 70)
    print("SEN-2 LULC U-NET TRAINING")
    print("=" * 70)

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = get_device()

    # --------------------------------------------------
    # Create checkpoint directory
    # --------------------------------------------------

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # DataLoaders
    # --------------------------------------------------

    print()
    print("Loading dataset...")

    (
        train_loader,
        val_loader,
        test_loader,
    ) = get_segmentation_dataloaders(
        dataset_root=DATASET_ROOT,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    print()
    print(
        f"Training samples   : "
        f"{len(train_loader.dataset):,}"
    )

    print(
        f"Validation samples : "
        f"{len(val_loader.dataset):,}"
    )

    print(
        f"Test samples       : "
        f"{len(test_loader.dataset):,}"
    )

    print(
        f"Batch size         : "
        f"{BATCH_SIZE}"
    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = UNet(
        in_channels=IN_CHANNELS,
        num_classes=NUM_CLASSES,
        base_channels=BASE_CHANNELS,
    ).to(device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print()
    print(
        f"Model parameters   : "
        f"{total_parameters:,}"
    )

    # --------------------------------------------------
    # Class weights
    # --------------------------------------------------

    class_weights = torch.tensor(
        [
            2.7733,
            2.4912,
            0.5475,
            0.2856,
            0.1107,
            0.0636,
            0.7281,
        ],
        dtype=torch.float32,
        device=device,
    )

    print()
    print("Class weights:")
    print(
        class_weights
    )

    # --------------------------------------------------
    # Loss
    # --------------------------------------------------

    criterion = CombinedSegmentationLoss(
        class_weights=class_weights,
        ce_weight=CE_WEIGHT,
        dice_weight=DICE_WEIGHT,
        ignore_index=255,
    ).to(device)

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------
    # Learning-rate scheduler
    # --------------------------------------------------

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    # --------------------------------------------------
    # Training history
    # --------------------------------------------------

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_pixel_accuracy": [],
        "val_mean_iou": [],
        "learning_rate": [],
    }

    best_val_loss = float("inf")

    epochs_without_improvement = 0

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    print()
    print("=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)

    for epoch in range(
        1,
        NUM_EPOCHS + 1,
    ):

        print()
        print(
            f"Epoch {epoch}/{NUM_EPOCHS}"
        )

        # --------------------------------------------------
        # Training
        # --------------------------------------------------

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        # --------------------------------------------------
        # Validation
        # --------------------------------------------------

        (
            val_loss,
            val_pixel_accuracy,
            val_mean_iou,
        ) = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        # --------------------------------------------------
        # Scheduler
        # --------------------------------------------------

        scheduler.step(
            val_loss
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        # --------------------------------------------------
        # Store history
        # --------------------------------------------------

        history["train_loss"].append(
            train_loss
        )

        history["val_loss"].append(
            val_loss
        )

        history[
            "val_pixel_accuracy"
        ].append(
            val_pixel_accuracy
        )

        history[
            "val_mean_iou"
        ].append(
            val_mean_iou
        )

        history[
            "learning_rate"
        ].append(
            current_lr
        )

        # --------------------------------------------------
        # Display results
        # --------------------------------------------------

        print(
            f"Train Loss       : "
            f"{train_loss:.4f}"
        )

        print(
            f"Validation Loss  : "
            f"{val_loss:.4f}"
        )

        print(
            f"Pixel Accuracy   : "
            f"{val_pixel_accuracy:.4f}"
        )

        print(
            f"Mean IoU         : "
            f"{val_mean_iou:.4f}"
        )

        print(
            f"Learning Rate    : "
            f"{current_lr:.6f}"
        )

        # --------------------------------------------------
        # Save best model
        # --------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict":
                        model.state_dict(),
                    "optimizer_state_dict":
                        optimizer.state_dict(),
                    "val_loss":
                        val_loss,
                    "val_pixel_accuracy":
                        val_pixel_accuracy,
                    "val_mean_iou":
                        val_mean_iou,
                    "class_weights":
                        class_weights.cpu(),
                },
                BEST_MODEL_PATH,
            )

            print()
            print(
                "✅ Best model saved."
            )

        else:

            epochs_without_improvement += 1

            print(
                f"No improvement for "
                f"{epochs_without_improvement} "
                f"epoch(s)."
            )

        # --------------------------------------------------
        # Save history
        # --------------------------------------------------

        with open(
            HISTORY_PATH,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                history,
                file,
                indent=4,
            )

        # --------------------------------------------------
        # Early stopping
        # --------------------------------------------------

        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print()
            print(
                "Early stopping triggered."
            )

            break

    # --------------------------------------------------
    # Training complete
    # --------------------------------------------------

    print()
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print()
    print(
        f"Best validation loss: "
        f"{best_val_loss:.4f}"
    )

    print()
    print(
        f"Best checkpoint:"
    )

    print(
        f"  {BEST_MODEL_PATH}"
    )

    print()
    print(
        f"Training history:"
    )

    print(
        f"  {HISTORY_PATH}"
    )


if __name__ == "__main__":
    main()