import torch
import numpy as np


CLASS_NAMES = [
    "urban_land",
    "agriculture_land",
    "rangeland",
    "forest_land",
    "water",
    "barren_land",
    "unknown",
]


def evaluate_segmentation(
    model,
    loader,
    device,
    num_classes=7,
    ignore_index=6,
):
    """
    Evaluate a segmentation model using:

    - Pixel Accuracy
    - Per-class IoU
    - Mean IoU
    - Per-class Dice
    - Mean Dice
    """

    model.eval()

    confusion_matrix = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64,
    )

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(device)

            logits = model(images)

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            predictions = (
                predictions.cpu().numpy()
            )

            masks = masks.numpy()

            for pred, target in zip(
                predictions,
                masks,
            ):

                valid = (
                    target != ignore_index
                )

                pred = pred[valid]
                target = target[valid]

                for t, p in zip(
                    target,
                    pred,
                ):

                    confusion_matrix[
                        t,
                        p
                    ] += 1

    # --------------------------------------------------
    # Metrics
    # --------------------------------------------------

    per_class_iou = []
    per_class_dice = []

    for class_index in range(
        num_classes
    ):

        if class_index == ignore_index:
            per_class_iou.append(
                float("nan")
            )

            per_class_dice.append(
                float("nan")
            )

            continue

        true_positive = (
            confusion_matrix[
                class_index,
                class_index
            ]
        )

        false_positive = (
            confusion_matrix[
                :,
                class_index
            ].sum()
            - true_positive
        )

        false_negative = (
            confusion_matrix[
                class_index,
                :
            ].sum()
            - true_positive
        )

        union = (
            true_positive
            + false_positive
            + false_negative
        )

        if union == 0:

            iou = float("nan")

        else:

            iou = (
                true_positive
                / union
            )

        denominator = (
            2 * true_positive
            + false_positive
            + false_negative
        )

        if denominator == 0:

            dice = float("nan")

        else:

            dice = (
                2 * true_positive
                / denominator
            )

        per_class_iou.append(iou)
        per_class_dice.append(dice)

    # --------------------------------------------------
    # Mean Metrics
    # --------------------------------------------------

    mean_iou = np.nanmean(
        per_class_iou
    )

    mean_dice = np.nanmean(
        per_class_dice
    )

    # --------------------------------------------------
    # Pixel Accuracy
    # --------------------------------------------------

    correct = np.trace(
        confusion_matrix
    )

    total = (
        confusion_matrix.sum()
    )

    pixel_accuracy = (
        correct / total
        if total > 0
        else 0.0
    )

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    results = {
        "pixel_accuracy": pixel_accuracy,
        "mean_iou": mean_iou,
        "mean_dice": mean_dice,
        "per_class_iou": {
            CLASS_NAMES[i]: per_class_iou[i]
            for i in range(num_classes)
            if i != ignore_index
        },
        "per_class_dice": {
            CLASS_NAMES[i]: per_class_dice[i]
            for i in range(num_classes)
            if i != ignore_index
        },
        "confusion_matrix": confusion_matrix,
    }

    return results