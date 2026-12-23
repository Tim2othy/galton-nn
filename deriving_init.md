        for i in range(n):
            p = probs[i, : i + 1]  # probabilities at layer i
            w = self.weights[i, : i + 1]    # left-probabilities at layer i
            probs[i + 1, : i + 1] += p * w  # go left
            probs[i + 1, 1 : i + 2] += p * (1 - w)  # go right
