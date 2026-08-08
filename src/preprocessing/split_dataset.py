"""
Split the EuroSAT dataset into Train / Validation / Test sets.

Author: Shraavya
Project: GeoVision AI
"""

from pathlib import Path
import random
import shutil

# ----------------------------
# Configuration
# ----------------------------

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = BASE_DIR / "datasets" / "eurosat_original"

DEST_DIR = BASE_DIR / "datasets" / "processed" / "eurosat"

random.seed(SEED)


def split_dataset():

    print("=" * 60)
    print("Creating Train / Validation / Test Split")
    print("=" * 60)

    total_train = 0
    total_val = 0
    total_test = 0

    classes = sorted(
        [folder for folder in SOURCE_DIR.iterdir() if folder.is_dir()]
    )

    for cls in classes:

        images = list(cls.glob("*"))

        random.shuffle(images)

        n = len(images)

        train_end = int(n * TRAIN_RATIO)
        val_end = train_end + int(n * VAL_RATIO)

        train_images = images[:train_end]
        val_images = images[train_end:val_end]
        test_images = images[val_end:]

        # Create folders
        train_folder = DEST_DIR / "train" / cls.name
        val_folder = DEST_DIR / "val" / cls.name
        test_folder = DEST_DIR / "test" / cls.name

        train_folder.mkdir(parents=True, exist_ok=True)
        val_folder.mkdir(parents=True, exist_ok=True)
        test_folder.mkdir(parents=True, exist_ok=True)

        # Copy images
        for image in train_images:
            shutil.copy(image, train_folder / image.name)

        for image in val_images:
            shutil.copy(image, val_folder / image.name)

        for image in test_images:
            shutil.copy(image, test_folder / image.name)

        print(f"\n{cls.name}")
        print(f"Train : {len(train_images)}")
        print(f"Val   : {len(val_images)}")
        print(f"Test  : {len(test_images)}")

        total_train += len(train_images)
        total_val += len(val_images)
        total_test += len(test_images)

    print("\n" + "=" * 60)
    print("Dataset Split Complete")
    print("=" * 60)

    print(f"Train Images : {total_train}")
    print(f"Validation   : {total_val}")
    print(f"Test Images  : {total_test}")
    print(f"Total Images : {total_train + total_val + total_test}")


if __name__ == "__main__":
    split_dataset()