"""
Image augmentation pipelines for GeoVision AI.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

# Dataset statistics (EuroSAT)
MEAN = [0.3444, 0.3803, 0.4078]
STD = [0.0914, 0.0651, 0.0552]


def get_train_transform():

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),

        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),

        A.Normalize(mean=MEAN, std=STD),

        ToTensorV2()
    ])


def get_val_transform():

    return A.Compose([
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2()
    ])


def get_test_transform():

    return A.Compose([
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2()
    ])