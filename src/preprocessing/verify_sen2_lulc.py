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
    "train": {
        "images": DATASET_ROOT / "train_images" / "train",
        "masks": DATASET_ROOT / "train_masks" / "train",
    },
    "val": {
        "images": DATASET_ROOT / "val_images" / "val",
        "masks": DATASET_ROOT / "val_masks" / "val",
    },
    "test": {
        "images": DATASET_ROOT / "test_images" / "test",
        "masks": DATASET_ROOT / "test_masks" / "test",
    },
}


# ============================================================
# Helper
# ============================================================

def get_image_files(path):
    return sorted(
        [
            p for p in path.iterdir()
            if p.suffix.lower() in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]
        ]
    )


# ============================================================
# Main Verification
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("SEN-2 LULC DATASET VERIFICATION")
    print("=" * 70)

    print(f"\nDataset root:")
    print(DATASET_ROOT)

    if not DATASET_ROOT.exists():
        print("\n❌ Dataset directory not found!")
        return

    global_mask_distribution = Counter()

    # --------------------------------------------------------
    # Check every split
    # --------------------------------------------------------

    for split, paths in SPLITS.items():

        image_dir = paths["images"]
        mask_dir = paths["masks"]

        print("\n" + "-" * 70)
        print(f"{split.upper()} SPLIT")
        print("-" * 70)

        print(f"Images: {image_dir}")
        print(f"Masks : {mask_dir}")

        if not image_dir.exists():
            print("❌ Image directory missing!")
            continue

        if not mask_dir.exists():
            print("❌ Mask directory missing!")
            continue

        image_files = get_image_files(image_dir)
        mask_files = get_image_files(mask_dir)

        print(f"\nImage count: {len(image_files)}")
        print(f"Mask count : {len(mask_files)}")

        # ----------------------------------------------------
        # Match filenames
        # ----------------------------------------------------

        image_stems = {
            p.stem
            for p in image_files
        }

        mask_stems = {
            p.stem
            for p in mask_files
        }

        missing_masks = image_stems - mask_stems
        missing_images = mask_stems - image_stems

        if missing_masks:
            print(
                f"\n⚠️ Images without masks: "
                f"{len(missing_masks)}"
            )

            print(
                "Examples:",
                list(sorted(missing_masks))[:10]
            )

        if missing_images:
            print(
                f"\n⚠️ Masks without images: "
                f"{len(missing_images)}"
            )

            print(
                "Examples:",
                list(sorted(missing_images))[:10]
            )

        if not missing_masks and not missing_images:
            print("\n✅ Every image has a matching mask.")

        # ----------------------------------------------------
        # Inspect first image
        # ----------------------------------------------------

        if image_files:

            image_path = image_files[0]

            try:

                image = Image.open(image_path)

                print("\nFirst image:")
                print(f"  File      : {image_path.name}")
                print(f"  Size      : {image.size}")
                print(f"  Mode      : {image.mode}")
                print(f"  Format    : {image.format}")

            except Exception as e:

                print(
                    f"\n❌ Could not read image "
                    f"{image_path.name}: {e}"
                )

        # ----------------------------------------------------
        # Inspect first mask
        # ----------------------------------------------------

        if mask_files:

            mask_path = mask_files[0]

            print("\nFirst mask:")
            print(f"  File      : {mask_path.name}")

            try:

                with rasterio.open(mask_path) as src:

                    mask = src.read(1)

                    print(f"  Width     : {src.width}")
                    print(f"  Height    : {src.height}")
                    print(f"  Bands     : {src.count}")
                    print(f"  Dtype     : {src.dtypes[0]}")
                    print(f"  CRS       : {src.crs}")

                    unique_values, counts = np.unique(
                        mask,
                        return_counts=True
                    )

                    print("\n  Unique mask values:")

                    for value, count in zip(
                        unique_values,
                        counts
                    ):

                        percentage = (
                            count / mask.size
                        ) * 100

                        print(
                            f"    {value:>5} : "
                            f"{count:>12,} pixels "
                            f"({percentage:>7.3f}%)"
                        )

                    # Add to global distribution
                    for value, count in zip(
                        unique_values,
                        counts
                    ):

                        global_mask_distribution[
                            int(value)
                        ] += int(count)

            except Exception as e:

                print(
                    f"\n❌ Could not read mask "
                    f"{mask_path.name}: {e}"
                )

    # ========================================================
    # Global Distribution
    # ========================================================

    print("\n" + "=" * 70)
    print("GLOBAL MASK CLASS DISTRIBUTION")
    print("=" * 70)

    total_pixels = sum(
        global_mask_distribution.values()
    )

    if total_pixels == 0:

        print("\n❌ No mask pixels were found.")
        return

    print(
        f"\nTotal valid mask pixels inspected: "
        f"{total_pixels:,}"
    )

    print("\nClass distribution:")

    for value, count in sorted(
        global_mask_distribution.items()
    ):

        percentage = (
            count / total_pixels
        ) * 100

        print(
            f"  Class {value:>3}: "
            f"{count:>15,} pixels "
            f"({percentage:>7.3f}%)"
        )

    print("\n" + "=" * 70)
    print("VERIFICATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()