import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# Combined Segmentation Loss
# Weighted Cross-Entropy + Class-Weighted Dice Loss
# --------------------------------------------------

class CombinedSegmentationLoss(nn.Module):

    def __init__(
        self,
        class_weights=None,
        ce_weight=0.5,
        dice_weight=0.5,
        ignore_index=255,
    ):
        super().__init__()

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index

        # --------------------------------------------------
        # Class Weights
        # --------------------------------------------------

        if class_weights is not None:

            if not isinstance(
                class_weights,
                torch.Tensor,
            ):
                class_weights = torch.tensor(
                    class_weights,
                    dtype=torch.float32,
                )
            else:
                class_weights = (
                    class_weights
                    .clone()
                    .detach()
                    .float()
                )

            if class_weights.numel() != 7:
                raise ValueError(
                    "class_weights must contain "
                    "exactly 7 values for classes 0–6."
                )

        self.register_buffer(
            "class_weights",
            class_weights,
        )

    # --------------------------------------------------
    # Cross-Entropy Loss
    # --------------------------------------------------

    def cross_entropy_loss(
        self,
        logits,
        targets,
    ):

        return F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            ignore_index=self.ignore_index,
        )

    # --------------------------------------------------
    # Class-Weighted Dice Loss
    # --------------------------------------------------

    def dice_loss(
        self,
        logits,
        targets,
    ):

        num_classes = logits.shape[1]

        probabilities = F.softmax(
            logits,
            dim=1,
        )

        # --------------------------------------------------
        # Valid Pixels
        # --------------------------------------------------

        valid_mask = (
            targets != self.ignore_index
        )

        safe_targets = targets.clone()

        safe_targets[
            ~valid_mask
        ] = 0

        # --------------------------------------------------
        # One-Hot Targets
        # --------------------------------------------------

        one_hot = F.one_hot(
            safe_targets,
            num_classes=num_classes,
        )

        one_hot = one_hot.permute(
            0,
            3,
            1,
            2,
        ).float()

        # --------------------------------------------------
        # Remove Ignored Pixels
        # --------------------------------------------------

        valid_mask = (
            valid_mask
            .unsqueeze(1)
            .float()
        )

        probabilities = (
            probabilities
            * valid_mask
        )

        one_hot = (
            one_hot
            * valid_mask
        )

        # --------------------------------------------------
        # Dice Calculation
        # --------------------------------------------------

        intersection = (
            probabilities
            * one_hot
        ).sum(
            dim=(0, 2, 3)
        )

        denominator = (
            probabilities.sum(
                dim=(0, 2, 3)
            )
            + one_hot.sum(
                dim=(0, 2, 3)
            )
        )

        dice = (
            2.0 * intersection + 1e-6
        ) / (
            denominator + 1e-6
        )

        # --------------------------------------------------
        # Remove Ignored Class
        # --------------------------------------------------

        if self.ignore_index >= 0:

            valid_classes = [
                i
                for i in range(num_classes)
                if i != self.ignore_index
            ]

        else:

            valid_classes = list(
                range(num_classes)
            )

        dice = dice[
            valid_classes
        ]

        # --------------------------------------------------
        # Class-Weighted Dice
        # --------------------------------------------------

        if self.class_weights is not None:

            weights = self.class_weights[
                valid_classes
            ]

            weights = (
                weights
                / weights.sum()
            )

            dice_loss = (
                1.0 - dice
            )

            return (
                dice_loss
                * weights
            ).sum()

        # --------------------------------------------------
        # Standard Dice
        # --------------------------------------------------

        return 1.0 - dice.mean()

    # --------------------------------------------------
    # Combined Loss
    # --------------------------------------------------

    def forward(
        self,
        logits,
        targets,
    ):

        ce_loss = self.cross_entropy_loss(
            logits,
            targets,
        )

        dice_loss = self.dice_loss(
            logits,
            targets,
        )

        total_loss = (
            self.ce_weight * ce_loss
            + self.dice_weight * dice_loss
        )

        return total_loss