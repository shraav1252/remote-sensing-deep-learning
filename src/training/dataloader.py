import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from torch.utils.data import DataLoader

from src.datasets.eurosat_dataset import EuroSATDataset
from src.preprocessing.augmentations import (
    get_train_transform,
    get_val_transform,
    get_test_transform,
)

BASE_DIR = PROJECT_ROOT

DATASET_DIR = BASE_DIR / "datasets" / "processed" / "eurosat"


def get_dataloaders(batch_size=32):

    train_dataset = EuroSATDataset(
        DATASET_DIR / "train",
        transform=get_train_transform()
    )

    val_dataset = EuroSATDataset(
        DATASET_DIR / "val",
        transform=get_val_transform()
    )

    test_dataset = EuroSATDataset(
        DATASET_DIR / "test",
        transform=get_test_transform()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    return train_loader, val_loader, test_loader

if __name__ == "__main__":

    train_loader, val_loader, test_loader = get_dataloaders()

    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")

    images, labels = next(iter(train_loader))

    print(f"Image batch shape: {images.shape}")
    print(f"Label batch shape: {labels.shape}")