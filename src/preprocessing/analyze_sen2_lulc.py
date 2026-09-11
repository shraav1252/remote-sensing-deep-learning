from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image
import rasterio


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = PROJECT_ROOT / "datasets" / "sen2_lulc"

SPLITS = {
    "train": DATASET_ROOT / "train_masks" / "train",
    "val": DATASET_ROOT / "val_masks" / "val",
    "test": DATASET_ROOT / "test_masks" / "test",
}


# ============================================================
# Sen-2 LULC Classes
# ============================================================

CLASS_NAMES = {
    0: "unclassified",
    1: "water",
    2: "dense_forest",
    3: "built_up",
    4: "agriculture",
    5: "barren_land",
    6: "fallow_land",
    7: "sparse_forest",
}


# ============================================================
# Analyze One Split
# ============================================================

def analyze_split(split_name, mask_dir):

    print("\n" + "=" * 70)
    print(f"{split_name.upper()} MASK ANALYSIS")
    print("=" * 70)

    mask_files = sorted(
        mask_dir.glob("*.tif")
    )

    print(f"Mask files: {len(mask_files):,}")

    class_counts = Counter()

    total_pixels = 0

    for index, mask_path in enumerate(mask_files):

        with rasterio.open(mask_path) as src:

            mask = src.read(1)

        values, counts = np.unique(
            mask,
            return_counts=True,
        )

        for value, count in zip(
            values,
            counts,
        ):

            class_counts[int(value)] += int(count)

        total_pixels += mask.size

        if (index + 1) % 10000 == 0:

            print(
                f"Processed "
                f"{index + 1:,}/"
                f"{len(mask_files):,} masks..."
            )

    print(
        f"\nTotal pixels: "
        f"{total_pixels:,}"
    )

    print("\nClass distribution:")
    print("-" * 70)

    print(
        f"{'ID':>5}"
        f"{'Class':20}"
        f"{'Pixels':>18}"
        f"{'Percentage':>15}"
    )

    print("-" * 70)

    for class_id in sorted(CLASS_NAMES):

        count = class_counts.get(
            class_id,
            0,
        )

        percentage = (
            count / total_pixels * 100
            if total_pixels > 0
            else 0
        )

        print(
            f"{class_id:>5}"
            f"{CLASS_NAMES[class_id]:20}"
            f"{count:>18,}"
            f"{percentage:>14.3f}%"
        )

    print("-" * 70)

    return class_counts, total_pixels


# ============================================================
# Main
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("SEN-2 LULC DATASET ANALYSIS")
    print("=" * 70)

    global_counts = Counter()
    global_pixels = 0

    split_results = {}

    # --------------------------------------------------------
    # Analyze train / validation / test
    # --------------------------------------------------------

    for split_name, mask_dir in SPLITS.items():

        if not mask_dir.exists():

            print(
                f"\n❌ Missing directory: "
                f"{mask_dir}"
            )

            continue

        counts, pixels = analyze_split(
            split_name,
            mask_dir,
        )

        split_results[split_name] = (
            counts,
            pixels,
        )

        global_counts.update(counts)
        global_pixels += pixels

    # --------------------------------------------------------
    # Global distribution
    # --------------------------------------------------------

    print("\n\n" + "=" * 70)
    print("COMPLETE DATASET DISTRIBUTION")
    print("=" * 70)

    print(
        f"\nTotal pixels analyzed: "
        f"{global_pixels:,}"
    )

    print("\n")
    print(
        f"{'ID':>5}"
        f"{'Class':20}"
        f"{'Pixels':>18}"
        f"{'Percentage':>15}"
    )

    print("-" * 70)

    for class_id in sorted(CLASS_NAMES):

        count = global_counts.get(
            class_id,
            0,
        )

        percentage = (
            count / global_pixels * 100
            if global_pixels > 0
            else 0
        )

        print(
            f"{class_id:>5}"
            f"{CLASS_NAMES[class_id]:20}"
            f"{count:>18,}"
            f"{percentage:>14.3f}%"
        )

    print("-" * 70)

    # --------------------------------------------------------
    # Minimum / maximum representation
    # --------------------------------------------------------

    valid_classes = {
        class_id: count
        for class_id, count
        in global_counts.items()
        if class_id != 0
    }

    if valid_classes:

        most_common = max(
            valid_classes,
            key=valid_classes.get,
        )

        least_common = min(
            valid_classes,
            key=valid_classes.get,
        )

        print(
            f"\nMost represented class: "
            f"{CLASS_NAMES[most_common]} "
            f"({global_counts[most_common]:,} pixels)"
        )

        print(
            f"Least represented class: "
            f"{CLASS_NAMES[least_common]} "
            f"({global_counts[least_common]:,} pixels)"
        )

    # --------------------------------------------------------
    # Image / mask dimensions
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("IMAGE / MASK DIMENSION CHECK")
    print("=" * 70)

    sample_image = (
        DATASET_ROOT
        / "train_images"
        / "train"
        / "100114.png"
    )

    sample_mask = (
        DATASET_ROOT
        / "train_masks"
        / "train"
        / "100114.tif"
    )

    if sample_image.exists():

        image = Image.open(
            sample_image
        )

        print(
            f"\nImage size: "
            f"{image.size}"
        )

        print(
            f"Image mode: "
            f"{image.mode}"
        )

    if sample_mask.exists():

        with rasterio.open(
            sample_mask
        ) as src:

            print(
                f"Mask size: "
                f"({src.width}, {src.height})"
            )

            print(
                f"Mask bands: "
                f"{src.count}"
            )

            print(
                f"Mask dtype: "
                f"{src.dtypes[0]}"
            )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()