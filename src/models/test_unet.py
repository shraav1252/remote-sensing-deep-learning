import torch

from src.models.unet import UNet


def main():

    print("=" * 70)
    print("U-NET SEGMENTATION MODEL VERIFICATION")
    print("=" * 70)

    # --------------------------------------------------
    # Configuration
    # --------------------------------------------------

    batch_size = 8
    in_channels = 3
    num_classes = 7
    image_size = 64

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice: {device}")

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = UNet(
        in_channels=in_channels,
        num_classes=num_classes,
        base_channels=32,
    ).to(device)

    model.eval()

    # --------------------------------------------------
    # Dummy input
    # --------------------------------------------------

    x = torch.randn(
        batch_size,
        in_channels,
        image_size,
        image_size,
        device=device,
    )

    print("\nInput shape:")
    print(f"  {x.shape}")

    # --------------------------------------------------
    # Forward pass
    # --------------------------------------------------

    with torch.no_grad():

        output = model(x)

    print("\nOutput shape:")
    print(f"  {output.shape}")

    # --------------------------------------------------
    # Parameter count
    # --------------------------------------------------

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nModel parameters:")
    print(f"  Total parameters    : {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # --------------------------------------------------
    # Verification
    # --------------------------------------------------

    expected_shape = (
        batch_size,
        num_classes,
        image_size,
        image_size,
    )

    assert output.shape == expected_shape, (
        f"Unexpected output shape: "
        f"{output.shape}. "
        f"Expected: {expected_shape}"
    )

    assert output.dtype == torch.float32, (
        f"Unexpected output dtype: {output.dtype}"
    )

    print("\nExpected:")
    print(
        f"  Input  : [{batch_size}, "
        f"{in_channels}, {image_size}, {image_size}]"
    )
    print(
        f"  Output : [{batch_size}, "
        f"{num_classes}, {image_size}, {image_size}]"
    )
    print("  Output dtype : torch.float32")

    print("\n" + "=" * 70)
    print("✅ U-NET MODEL VERIFICATION SUCCESSFUL")
    print("=" * 70)


if __name__ == "__main__":
    main()