"""
EuroSAT Dataset
"""

from pathlib import Path

import cv2
from torch.utils.data import Dataset


class EuroSATDataset(Dataset):

    def __init__(self, root_dir, transform=None):

        self.root_dir = Path(root_dir)
        self.transform = transform

        self.classes = sorted(
            [folder.name for folder in self.root_dir.iterdir()
             if folder.is_dir()]
        )

        self.class_to_idx = {
            cls: idx
            for idx, cls in enumerate(self.classes)
        }

        self.samples = []

        for cls in self.classes:

            class_folder = self.root_dir / cls

            for image_path in class_folder.glob("*"):

                self.samples.append(
                    (
                        image_path,
                        self.class_to_idx[cls]
                    )
                )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:

            image = self.transform(image=image)["image"]

        return image, label