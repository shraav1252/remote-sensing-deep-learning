from pathlib import Path
import random

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent

EUROSAT_PATH = BASE_DIR / "datasets" / "eurosat_original"

OUTPUT_DIR = BASE_DIR / "outputs" / "dataset_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_eurosat():
    print("=" * 60)
    print("EUROSAT DATASET")
    print("=" * 60)

    classes = sorted([folder for folder in EUROSAT_PATH.iterdir() if folder.is_dir()])

    total_images = 0

    for cls in classes:
        images = list(cls.glob("*"))

        print(f"{cls.name:<20} {len(images)} images")

        total_images += len(images)

    print(f"\nTotal Classes : {len(classes)}")
    print(f"Total Images  : {total_images}")

    return classes


def show_random_images(classes):

    plt.figure(figsize=(15,8))

    for i, cls in enumerate(classes):

        image_path = random.choice(list(cls.glob("*")))

        img = Image.open(image_path)

        plt.subplot(2,5,i+1)

        plt.imshow(img)

        plt.title(cls.name)

        plt.axis("off")

    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "sample_images.png", dpi=300)

    plt.show()

    plt.close()

def plot_class_distribution(classes):

    class_names = []
    counts = []

    for cls in classes:

        class_names.append(cls.name)

        counts.append(len(list(cls.glob("*"))))

    plt.figure(figsize=(12,6))

    plt.bar(class_names, counts)

    plt.xticks(rotation=45)

    plt.ylabel("Number of Images")

    plt.title("EuroSAT Class Distribution")

    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=300)

    plt.show()

    plt.close()

def image_resolution_statistics(classes):

    print("Starting resolution analysis...")

    widths = []
    heights = []

    for cls in classes:
        print(f"Processing {cls.name}...")

        for image_path in cls.glob("*"):
            img = Image.open(image_path)
            w, h = img.size

            widths.append(w)
            heights.append(h)

    print("Finished reading images.")

    print("\nImage Resolution Statistics")
    print("----------------------------")

    print(f"Minimum Width : {min(widths)}")
    print(f"Maximum Width : {max(widths)}")
    print(f"Minimum Height: {min(heights)}")
    print(f"Maximum Height: {max(heights)}")

    plt.figure(figsize=(8,6))

    plt.hist(widths, bins=10)

    plt.title("Image Width Distribution")
    plt.xlabel("Width")
    plt.ylabel("Frequency")

    plt.tight_layout()

    print("Saving figure...")

    plt.savefig(OUTPUT_DIR / "image_resolution_distribution.png", dpi=300)

    print("Figure saved.")

    plt.show()

    plt.close()


if __name__ == "__main__":
    classes = analyze_eurosat()

    plot_class_distribution(classes)

    show_random_images(classes)

    image_resolution_statistics(classes)