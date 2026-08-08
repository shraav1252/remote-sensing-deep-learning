from src.utils.history import save_history
from src.utils.logger import save_training_log
from src.utils.plots import plot_training_curves


def save_training_artifacts(history, epoch, output_dir):
    """
    Save all training artifacts for the current epoch.
    """

    save_history(
        history,
        output_dir,
    )

    save_training_log(
        history,
        output_dir,
    )

    plot_training_curves(
        history,
        output_dir,
    )

    print(f"✓ Epoch {epoch + 1} artifacts saved.")