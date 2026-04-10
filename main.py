import numpy as np

from model import GaltonBoard

num_layers = 15

# Create target vector
num_bins = num_layers + 1
target_quad = np.zeros(num_bins)

for i in range(num_bins):
    target_quad[i] = (i - (num_bins - 1) / 2) ** 2

target_harder = [0.0, 5.0, 3.0, 0.0, 2.0, 1.0, 0.0, 7.0, 0.0, 2.0, 1.0]

target = np.array(target_quad)

target /= target.sum()


board = GaltonBoard(num_layers)

board.train(target, epochs=5000, lr=20.0, snapshot_every=2)
board.export_html("weights.html", target=target)
board.plot_loss()
board.plot(target)
