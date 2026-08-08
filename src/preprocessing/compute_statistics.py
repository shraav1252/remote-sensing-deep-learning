from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
EUROSAT_PATH = BASE_DIR / "datasets" / "eurosat_original"

transform = transforms.ToTensor()


def compute_mean_std():

    image_paths = []

    for class_folder in EUROSAT_PATH.iterdir():
        if class_folder.is_dir():
            image_paths.extend(class_folder.glob("*"))

    print(f"\nFound {len(image_paths)} images.\n")

    mean = torch.zeros(3)
    std = torch.zeros(3)

    for image_path in tqdm(image_paths):

        image = Image.open(image_path).convert("RGB")

        tensor = transform(image)

        mean += tensor.mean(dim=(1, 2))
        std += tensor.std(dim=(1, 2))

    mean /= len(image_paths)
    std /= len(image_paths)

    print("\nDataset Statistics")
    print("-----------------------")
    print("Mean :", mean)
    print("Std  :", std)

    return mean, std


if __name__ == "__main__":
    compute_mean_std()