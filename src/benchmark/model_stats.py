"""
Model Statistics
"""

from pathlib import Path
import torch


def count_parameters(model):
    """
    Count total and trainable parameters.
    """

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
    }


def get_model_size(model, save_path="temp_model.pth"):
    """
    Estimate model size in MB.
    """

    torch.save(
        model.state_dict(),
        save_path,
    )

    size_mb = (
        Path(save_path).stat().st_size
        / (1024 ** 2)
    )

    Path(save_path).unlink()

    return size_mb


def get_model_statistics(model):
    """
    Return all model statistics.
    """

    stats = count_parameters(model)

    stats["model_size_mb"] = get_model_size(model)

    return stats