import math


def calculate_class_weights(
    frequencies,
    ignore_index=6,
):

    weights = []

    for index, frequency in enumerate(
        frequencies
    ):

        if index == ignore_index:

            weights.append(0.0)

        elif frequency <= 0:

            weights.append(0.0)

        else:

            weights.append(
                1.0 / math.sqrt(
                    frequency
                )
            )

    # Normalize only valid classes
    valid_weights = [
        weight
        for index, weight in enumerate(weights)
        if index != ignore_index
        and weight > 0
    ]

    mean_weight = (
        sum(valid_weights)
        / len(valid_weights)
    )

    weights = [
        weight / mean_weight
        if index != ignore_index
        and weight > 0
        else 0.0
        for index, weight in enumerate(weights)
    ]

    return weights


if __name__ == "__main__":

    frequencies = [
        12.99,  # urban
        54.47,  # agriculture
        8.39,   # rangeland
        10.69,  # forest
        4.46,   # water
        8.90,   # barren
        0.09,   # unknown
    ]

    weights = calculate_class_weights(
        frequencies,
        ignore_index=6,
    )

    print(
        "Class weights:"
    )

    for index, weight in enumerate(
        weights
    ):

        print(
            f"Class {index}: "
            f"{weight:.4f}"
        )