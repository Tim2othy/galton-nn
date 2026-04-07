import matplotlib.pyplot as plt
import numpy as np


def simulate_galton_board(num_balls: int, num_layers: int, num_bins: int) -> None:
    # Each ball bounces left (0) or right (1) at each layer
    bounces = np.random.randint(0, 2, size=(num_balls, num_layers))
    positions = bounces.sum(axis=1)  # 0 to num_layers

    # Scale positions into bins
    bin_indices = np.floor(positions / num_layers * num_bins).astype(int)
    bin_indices = np.clip(bin_indices, 0, num_bins - 1)

    counts = np.bincount(bin_indices, minlength=num_bins)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(num_bins), counts, color="steelblue", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Bin")
    ax.set_ylabel("Ball count")
    ax.set_title(
        f"Galton Board — {num_balls} balls, {num_layers} layers, {num_bins} bins"
    )
    ax.set_xticks(range(num_bins))
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    manual = False
    if manual:
        num_balls = int(input("Number of balls: "))
        num_layers = int(input("Number of layers: "))
        num_bins = int(input("Number of bins: "))
    else:
        num_balls = 1000
        num_layers = 44
        num_bins = 44
    simulate_galton_board(num_balls, num_layers, num_bins)
