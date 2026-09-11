import torch
import torch.optim as optim

from src.datasets.sen2_lulc_segmentation import (
    get_segmentation_dataloaders,
)
from src.models.unet import UNet
from src.training.segmentation_loss import (
    CombinedSegmentationLoss,
)


def main():

    print("=" * 70)
    print("SEGMENTATION TRAINING SETUP VERIFICATION")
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
    # Dataset
    # --------------------------------------------------

    dataset_root = (
        "datasets/sen2_lulc"
    )

    train_loader, _, _ = (
        get_segmentation_dataloaders(
            dataset_root=dataset_root,
            batch_size=4,
            num_workers=0,
        )
    )

    print()
    print("Training samples:")
    print(" ", len(train_loader.dataset))

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = UNet(
        in_channels=3,
        num_classes=7,
        base_channels=32,
    ).to(device)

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

    # --------------------------------------------------
    # Loss
    # --------------------------------------------------

    criterion = CombinedSegmentationLoss(
        class_weights=class_weights,
        ce_weight=0.5,
        dice_weight=0.5,
        ignore_index=6,
    ).to(device)

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------

    optimizer = optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    # --------------------------------------------------
    # Get one batch
    # --------------------------------------------------

    images, masks = next(
        iter(train_loader)
    )

    images = images.to(device)
    masks = masks.to(device)

    print()
    print("Input batch:")
    print(" ", images.shape)

    print()
    print("Mask batch:")
    print(" ", masks.shape)

    print()
    print("Mask classes:")
    print(
        " ",
        sorted(
            masks.unique().tolist()
        ),
    )

    # --------------------------------------------------
    # Forward pass
    # --------------------------------------------------

    optimizer.zero_grad()

    outputs = model(images)

    print()
    print("Model output:")
    print(" ", outputs.shape)

    # --------------------------------------------------
    # Loss
    # --------------------------------------------------

    loss = criterion(
        outputs,
        masks,
    )

    print()
    print("Initial loss:")
    print(" ", loss.item())

    # --------------------------------------------------
    # Backward pass
    # --------------------------------------------------

    loss.backward()

    # --------------------------------------------------
    # Check gradients
    # --------------------------------------------------

    gradients_valid = True

    for parameter in model.parameters():

        if parameter.grad is not None:

            if torch.isnan(
                parameter.grad
            ).any():

                gradients_valid = False

            if torch.isinf(
                parameter.grad
            ).any():

                gradients_valid = False

    print()
    print("Gradients valid:")
    print(" ", gradients_valid)

    # --------------------------------------------------
    # Optimizer step
    # --------------------------------------------------

    optimizer.step()

    print()
    print("Optimizer step:")
    print(" successful")

    # --------------------------------------------------
    # Verification
    # --------------------------------------------------

    assert images.shape == (
        4,
        3,
        64,
        64,
    )

    assert masks.shape == (
        4,
        64,
        64,
    )

    assert outputs.shape == (
        4,
        7,
        64,
        64,
    )

    assert torch.isfinite(
        loss
    )

    assert gradients_valid

    print()
    print("=" * 70)
    print(
        "✅ SEGMENTATION TRAINING SETUP "
        "VERIFICATION SUCCESSFUL"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()