import torch

from src.training.segmentation_loss import (
    CombinedSegmentationLoss,
)


def main():

    print("=" * 70)
    print("SEGMENTATION LOSS VERIFICATION")
    print("=" * 70)

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("Device:", device)

    # --------------------------------------------------
    # Create dummy segmentation data
    # --------------------------------------------------

    batch_size = 4
    num_classes = 7
    height = 64
    width = 64

    logits = torch.randn(
        batch_size,
        num_classes,
        height,
        width,
        device=device,
        requires_grad=True,
    )

    # Create targets containing all 7 classes: 0–6
    targets = torch.randint(
        low=0,
        high=num_classes,
        size=(
            batch_size,
            height,
            width,
        ),
        device=device,
    )

    # --------------------------------------------------
    # Class weights
    # --------------------------------------------------

    # Temporary balanced weights for verification only.
    # Final weights will be calculated from the
    # SEN-2 LULC class distribution.
    class_weights = torch.ones(
        num_classes,
        dtype=torch.float32,
        device=device,
    )

    # --------------------------------------------------
    # Loss
    # --------------------------------------------------

    criterion = CombinedSegmentationLoss(
        class_weights=class_weights,
        ce_weight=0.5,
        dice_weight=0.5,
    ).to(device)

    # --------------------------------------------------
    # Forward pass
    # --------------------------------------------------

    loss = criterion(
        logits,
        targets,
    )

    print()
    print("Logits shape:")
    print(" ", logits.shape)

    print()
    print("Target shape:")
    print(" ", targets.shape)

    print()
    print("Target classes:")
    print(" ", sorted(targets.unique().tolist()))

    print()
    print("Loss:")
    print(" ", loss.item())

    # --------------------------------------------------
    # Backward pass
    # --------------------------------------------------

    loss.backward()

    print()
    print("Gradient available:")
    print(" ", logits.grad is not None)

    print()
    print("Gradient contains NaN:")
    print(" ", torch.isnan(logits.grad).any().item())

    print()
    print("Gradient contains Inf:")
    print(" ", torch.isinf(logits.grad).any().item())

    # --------------------------------------------------
    # Verification
    # --------------------------------------------------

    assert logits.shape == (
        batch_size,
        num_classes,
        height,
        width,
    )

    assert targets.shape == (
        batch_size,
        height,
        width,
    )

    assert set(
        targets.unique().tolist()
    ) == set(range(7))

    assert torch.isfinite(loss)

    assert logits.grad is not None

    assert not torch.isnan(
        logits.grad
    ).any()

    assert not torch.isinf(
        logits.grad
    ).any()

    print()
    print("=" * 70)
    print("✅ SEGMENTATION LOSS VERIFICATION SUCCESSFUL")
    print("=" * 70)


if __name__ == "__main__":
    main()