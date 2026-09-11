import torch

from src.datasets.sen2_lulc_segmentation import (
    get_segmentation_dataloaders,
)


# ==========================================================
# SEN-2 LULC SEGMENTATION DATALOADER VERIFICATION
# ==========================================================

def main():

    print("=" * 70)
    print("SEN-2 LULC SEGMENTATION DATALOADER VERIFICATION")
    print("=" * 70)

    # ------------------------------------------------------
    # Dataset
    # ------------------------------------------------------

    dataset_root = "datasets/sen2_lulc"

    train_loader, val_loader, test_loader = (
        get_segmentation_dataloaders(
            dataset_root=dataset_root,
            batch_size=8,
            num_workers=0,
        )
    )

    # ------------------------------------------------------
    # Dataset sizes
    # ------------------------------------------------------

    print("\nDataset sizes:")

    print(
        f"Train samples: {len(train_loader.dataset)}"
    )

    print(
        f"Validation samples: {len(val_loader.dataset)}"
    )

    print(
        f"Test samples: {len(test_loader.dataset)}"
    )

    # ------------------------------------------------------
    # Get one batch
    # ------------------------------------------------------

    images, masks = next(iter(train_loader))

    print("\nBatch information:")

    print(
        f"Image shape : {images.shape}"
    )

    print(
        f"Mask shape  : {masks.shape}"
    )

    print(
        f"Image dtype : {images.dtype}"
    )

    print(
        f"Mask dtype  : {masks.dtype}"
    )

    print(
        f"Image min   : {images.min().item():.4f}"
    )

    print(
        f"Image max   : {images.max().item():.4f}"
    )

    # ------------------------------------------------------
    # Mask values
    # ------------------------------------------------------

    unique_mask_values = torch.unique(
        masks
    ).tolist()

    print(
        f"\nMask values: {unique_mask_values}"
    )

    # ------------------------------------------------------
    # Expected values
    # ------------------------------------------------------

    print("\nExpected:")

    print(
        "Image shape : [8, 3, 64, 64]"
    )

    print(
        "Mask shape  : [8, 64, 64]"
    )

    print(
        "Image dtype : torch.float32"
    )

    print(
        "Mask dtype  : torch.int64"
    )

    print(
        "Image range : approximately [0, 1]"
    )

    print(
        "Mask values : 0–6"
    )

    # ------------------------------------------------------
    # Assertions
    # ------------------------------------------------------

    assert images.shape == (
        8,
        3,
        64,
        64,
    ), (
        f"Unexpected image shape: "
        f"{images.shape}"
    )

    assert masks.shape == (
        8,
        64,
        64,
    ), (
        f"Unexpected mask shape: "
        f"{masks.shape}"
    )

    assert images.dtype == torch.float32, (
        f"Unexpected image dtype: "
        f"{images.dtype}"
    )

    assert masks.dtype == torch.int64, (
        f"Unexpected mask dtype: "
        f"{masks.dtype}"
    )

    assert (
        images.min() >= 0.0
        and images.max() <= 1.0
    ), (
        "Image values are outside [0, 1]"
    )

    # SEN-2 LULC original IDs are 1–7.
    # Dataset converts them to 0–6 for PyTorch.
    assert set(unique_mask_values).issubset(
        set(range(7))
    ), (
        f"Unexpected mask values: "
        f"{unique_mask_values}"
    )

    # Make sure at least one valid class exists.
    assert len(unique_mask_values) > 0, (
        "Mask contains no valid classes."
    )

    print(
        "\n✅ DataLoader verification successful."
    )


if __name__ == "__main__":
    main()