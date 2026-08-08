import csv


def save_training_log(history, output_dir):
    """
    Save training metrics as a CSV file.

    Args:
        history (dict): Training history dictionary.
        output_dir (Path): Experiment output directory.
    """

    output_file = output_dir / "training_log.csv"

    with open(output_file, "w", newline="") as csvfile:

        writer = csv.writer(csvfile)

        writer.writerow([
            "Epoch",
            "Train Loss",
            "Validation Loss",
            "Train Accuracy",
            "Validation Accuracy",
        ])

        for epoch in range(len(history["train_loss"])):

            writer.writerow([
                epoch + 1,
                history["train_loss"][epoch],
                history["val_loss"][epoch],
                history["train_acc"][epoch],
                history["val_acc"][epoch],
            ])

    print(f"\nTraining log saved to:\n{output_file}")