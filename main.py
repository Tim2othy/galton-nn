import numpy as np

from model import GaltonBoard

num_layers = 10
board = GaltonBoard(num_layers)

# Target: a peaked distribution (put most mass in the centre)
target = np.zeros(num_layers + 1)
target[num_layers // 2] = 0.7
target[num_layers // 2 + 1] = 0.3

for epoch in range(500):
    loss = board.step(target, lr=0.5)
    if epoch % 50 == 0:
        print(f"epoch {epoch:4d}  loss={loss:.6f}")

board.plot(target)
