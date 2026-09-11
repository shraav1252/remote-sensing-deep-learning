from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class Sen2LULCSegmentationDataset(Dataset):

    def __init__(
        self,
        image_dir,
        mask_dir,
        transform=None,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform

        self.images = sorted(
            self.image_dir.glob("*.png")
        )

        self.masks = sorted(
            self.mask_dir.glob("*.tif")
        )

        if len(self.images) != len(self.masks):
            raise ValueError(
                f"Image/mask count mismatch: "
                f"{len(self.images)} images, "
                f"{len(self.masks)} masks"
            )

        image_names = {
            image.stem
            for image in self.images
        }

        mask_names = {
            mask.stem
            for mask in self.masks
        }

        if image_names != mask_names:
            missing_masks = image_names - mask_names
            missing_images = mask_names - image_names

            raise ValueError(
                "Image/mask filename mismatch.\n"
                f"Missing masks: {list(missing_masks)[:10]}\n"
                f"Missing images: {list(missing_images)[:10]}"
            )

        # Keep image-mask pairs aligned
        self.images = sorted(
            self.images,
            key=lambda x: x.stem,
        )

        self.masks = sorted(
            self.masks,
            key=lambda x: x.stem,
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]
        mask_path = self.masks[index]

        # --------------------------------------------------
        # Image
        # --------------------------------------------------

        image = Image.open(
            image_path
        ).convert("RGB")

        image = np.array(
            image,
            dtype=np.uint8,
        )

        # --------------------------------------------------
        # Mask
        # --------------------------------------------------

        mask = Image.open(
            mask_path
        )

        mask = np.array(
            mask,
            dtype=np.uint8,
        )

        # --------------------------------------------------
        # Convert SEN-2 LULC mask IDs
        # --------------------------------------------------
        #
        # Raw dataset:
        #   0 = unclassified
        #   1 = water
        #   2 = dense_forest
        #   3 = built_up
        #   4 = agriculture
        #   5 = barren_land
        #   6 = fallow_land
        #   7 = sparse_forest
        #
        # Training labels:
        #   0 = water
        #   1 = dense_forest
        #   2 = built_up
        #   3 = agriculture
        #   4 = barren_land
        #   5 = fallow_land
        #   6 = sparse_forest
        # 255 = unclassified / ignored
        # --------------------------------------------------

        mask = mask.astype(np.int64)

        # Mark unclassified pixels as ignore index
        mask[mask == 0] = 255

        # Shift valid class IDs 1–7 to 0–6
        valid_pixels = mask != 255
        mask[valid_pixels] = mask[valid_pixels] - 1

        # --------------------------------------------------
        # Transform
        # --------------------------------------------------

        if self.transform is not None:

            transformed = self.transform(
                image=image,
                mask=mask,
            )

            image = transformed["image"]
            mask = transformed["mask"]

        else:

            image = torch.from_numpy(
                image.transpose(2, 0, 1)
            ).float() / 255.0

            mask = torch.from_numpy(
                mask
            ).long()

        return image, mask


def get_segmentation_dataloaders(
    dataset_root,
    batch_size=32,
    num_workers=0,
    train_transform=None,
    val_transform=None,
    test_transform=None,
):

    dataset_root = Path(
        dataset_root
    )

    # --------------------------------------------------
    # Dataset paths
    # --------------------------------------------------

    train_image_dir = (
        dataset_root
        / "train_images"
        / "train"
    )

    train_mask_dir = (
        dataset_root
        / "train_masks"
        / "train"
    )

    val_image_dir = (
        dataset_root
        / "val_images"
        / "val"
    )

    val_mask_dir = (
        dataset_root
        / "val_masks"
        / "val"
    )

    test_image_dir = (
        dataset_root
        / "test_images"
        / "test"
    )

    test_mask_dir = (
        dataset_root
        / "test_masks"
        / "test"
    )

    # --------------------------------------------------
    # Datasets
    # --------------------------------------------------

    train_dataset = Sen2LULCSegmentationDataset(
        image_dir=train_image_dir,
        mask_dir=train_mask_dir,
        transform=train_transform,
    )

    val_dataset = Sen2LULCSegmentationDataset(
        image_dir=val_image_dir,
        mask_dir=val_mask_dir,
        transform=val_transform,
    )

    test_dataset = Sen2LULCSegmentationDataset(
        image_dir=test_image_dir,
        mask_dir=test_mask_dir,
        transform=test_transform,
    )

    # --------------------------------------------------
    # DataLoaders
    # --------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return (
        train_loader,
        val_loader,
        test_loader,
    )