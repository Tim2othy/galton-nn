import matplotlib.pyplot as plt
import numpy as np


class GaltonBoard:
    """
    A Galton board where each node holds a weight w in [0, 1]:
    the probability a ball goes LEFT. Right probability is (1 - w).

    Layer i (0-indexed) has (i + 1) nodes, so the full board has
    num_layers * (num_layers + 1) / 2 weights, stored in a lower-triangular
    matrix of shape (num_layers, num_layers).

    Forward pass: propagates a probability distribution from the single
    entry node down to (num_layers + 1) output bins.
    """

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        # weights[i, j] = P(go left) at node j in layer i, valid for j <= i
        # Initialise to a fair board (0.5 everywhere)
        self.weights = np.full((num_layers, num_layers), 0.5)
        self._probs = np.zeros((num_layers + 1, num_layers + 1))  # populated by forward()
        self.losses: list[float] = []

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self) -> np.ndarray:
        """Return the output probability distribution over (num_layers + 1) bins."""
        n = self.num_layers
        # probs[i, j] = probability of being at node j after passing through layer i
        probs = np.zeros((n + 1, n + 1))
        probs[0, 0] = 1.0

        for i in range(n):
            p = probs[i, : i + 1]           # probabilities at layer i
            w = self.weights[i, : i + 1]    # left-probabilities at layer i
            probs[i + 1, : i + 1]   += p * w         # go left
            probs[i + 1, 1 : i + 2] += p * (1 - w)  # go right

        self._probs = probs
        return probs[n, : n + 1]

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def loss(self, target: np.ndarray) -> float:
        """MSE between the output distribution and a target distribution."""
        output = self.forward()
        return float(np.mean((output - target) ** 2))

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------

    def backward(self, target: np.ndarray) -> np.ndarray:
        """
        Compute dL/d(weights) via backprop.
        Assumes forward() was already called (self._probs is populated).
        Returns gradient matrix with the same shape as self.weights.
        """
        n = self.num_layers
        output = self._probs[n, : n + 1]

        d_probs = np.zeros((n + 1, n + 1))
        d_probs[n, : n + 1] = 2 * (output - target) / (n + 1)  # dL/d(output)

        d_weights = np.zeros_like(self.weights)

        for i in range(n - 1, -1, -1):
            p = self._probs[i, : i + 1]
            w = self.weights[i, : i + 1]
            d_left  = d_probs[i + 1, : i + 1]
            d_right = d_probs[i + 1, 1 : i + 2]

            # gradient w.r.t. weights: p * (d_left - d_right)
            d_weights[i, : i + 1] = p * (d_left - d_right)

            # gradient w.r.t. incoming probabilities
            d_probs[i, : i + 1] += d_left * w + d_right * (1 - w)

        return d_weights

    def plot(self, target: np.ndarray) -> None:
        """Plot the current output distribution overlaid with the target."""

        output = self.forward()
        x = np.arange(self.num_layers + 1)
        width = 0.4

        _, ax = plt.subplots(figsize=(10, 5))
        ax.bar(
            x - width / 2, target, width, label="Target", color="steelblue", alpha=0.8
        )
        ax.bar(x + width / 2, output, width, label="Output", color="coral", alpha=0.8)
        ax.set_xlabel("Bin")
        ax.set_ylabel("Probability")
        ax.set_title("Galton Board — target vs output")
        ax.set_xticks(x)
        ax.legend()
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # Gradient descent step + training loop
    # ------------------------------------------------------------------

    def step(self, target: np.ndarray, lr: float = 0.1) -> float:
        """One gradient descent step. Returns the loss before the update."""
        current_loss = self.loss(target)   # also populates self._probs
        d_weights = self.backward(target)
        self.weights -= lr * d_weights
        self.weights = np.clip(self.weights, 0.0, 1.0)
        return current_loss

    def train(self, target: np.ndarray, epochs: int, lr: float) -> None:
        self.losses = []
        for epoch in range(epochs):
            loss = self.step(target=target, lr=lr)
            self.losses.append(loss)
            if epoch % (epochs // 10) == 0:
                print(f"epoch {epoch:4d}  loss={loss:.6f}")

    def plot_loss(self) -> None:
        _, ax = plt.subplots(figsize=(10, 4))
        ax.plot(self.losses, color="steelblue")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE)")
        ax.set_title("Training loss")
        plt.tight_layout()
        plt.show()
