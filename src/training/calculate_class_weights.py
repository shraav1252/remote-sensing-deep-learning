import torch


def main():

    print("=" * 70)
    print("SEN-2 LULC CLASS WEIGHT CALCULATION")
    print("=" * 70)

    # --------------------------------------------------
    # Complete SEN-2 LULC pixel distribution
    # --------------------------------------------------

    class_pixels = {
        0: 9_800_606,       # water
        1: 10_910_560,      # dense_forest
        2: 49_644_753,      # built_up
        3: 95_176_977,      # agriculture
        4: 245_548_309,     # barren_land
        5: 427_138_887,     # fallow_land
        6: 37_332_648,      # sparse_forest
    }

    class_names = {
        0: "water",
        1: "dense_forest",
        2: "built_up",
        3: "agriculture",
        4: "barren_land",
        5: "fallow_land",
        6: "sparse_forest",
    }

    # --------------------------------------------------
    # Calculate percentages
    # --------------------------------------------------

    total_pixels = sum(
        class_pixels.values()
    )

    percentages = {
        class_id:
        (pixels / total_pixels) * 100
        for class_id, pixels in class_pixels.items()
    }

    # --------------------------------------------------
    # Median-frequency balancing
    # --------------------------------------------------

    frequencies = torch.tensor(
        [
            class_pixels[i] / total_pixels
            for i in range(7)
        ],
        dtype=torch.float32,
    )

    median_frequency = torch.median(
        frequencies
    )

    weights = (
        median_frequency / frequencies
    )

    # Normalize weights so their mean is 1
    weights = (
        weights / weights.mean()
    )

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print()
    print("Total pixels:", f"{total_pixels:,}")

    print()
    print(
        f"{'ID':<5}"
        f"{'Class':<20}"
        f"{'Pixels':>15}"
        f"{'Percentage':>15}"
        f"{'Weight':>12}"
    )

    print("-" * 67)

    for class_id in range(7):

        print(
            f"{class_id:<5}"
            f"{class_names[class_id]:<20}"
            f"{class_pixels[class_id]:>15,}"
            f"{percentages[class_id]:>14.3f}%"
            f"{weights[class_id].item():>12.4f}"
        )

    print("-" * 67)

    print()
    print("Median class frequency:")
    print(
        f"  {median_frequency.item():.6f}"
    )

    print()
    print("Final class weights:")
    print(
        weights
    )

    print()
    print("Weights as Python list:")
    print(
        [
            round(
                weight.item(),
                4,
            )
            for weight in weights
        ]
    )

    # --------------------------------------------------
    # Verification
    # --------------------------------------------------

    assert len(weights) == 7
    assert torch.isfinite(weights).all()
    assert torch.all(weights > 0)

    print()
    print("=" * 70)
    print("✅ CLASS WEIGHT CALCULATION SUCCESSFUL")
    print("=" * 70)


if __name__ == "__main__":
    main()