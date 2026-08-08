import torch
from tqdm import tqdm

from src.evaluation.metrics import compute_metrics


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):

    model.eval()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in dataloader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return (
        running_loss / len(dataloader),
        correct / total,
    )


@torch.no_grad()
def evaluate_model(
    model,
    dataloader,
    device,
):

    model.eval()

    y_true = []
    y_pred = []

    progress = tqdm(
        dataloader,
        desc="Evaluating",
        leave=False,
    )

    for images, labels in progress:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predictions = outputs.max(1)

        y_true.extend(
            labels.cpu().numpy()
        )

        y_pred.extend(
            predictions.cpu().numpy()
        )

    metrics = compute_metrics(
        y_true,
        y_pred,
    )

    return metrics