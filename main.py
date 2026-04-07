import numpy as np

from model import GaltonBoard

num_layers = 10
board = GaltonBoard(num_layers)

# Create target vector
num_bins = num_layers + 1
target = np.zeros(num_bins)

for i in range(num_bins):
    target[i] = (i - (num_bins - 1) / 2) ** 2

sum_target = np.sum(target)
for i in range(num_bins):
    target[i] /= sum_target


for epoch in range(500):
    loss = board.step(target, lr=0.5)
    if epoch % 50 == 0:
        print(f"epoch {epoch:4d}  loss={loss:.6f}")

board.plot(target)
