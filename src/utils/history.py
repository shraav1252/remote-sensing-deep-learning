import json


def save_history(history, output_dir):
    """
    Save training history as JSON.
    """

    output_file = output_dir / "history.json"

    with open(output_file, "w") as f:
        json.dump(history, f, indent=4)

    print(f"\nTraining history saved to:\n{output_file}")