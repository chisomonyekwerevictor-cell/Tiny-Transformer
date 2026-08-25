import numpy as np

from config import D_MODEL, VOCAB_SIZE


class OutputLayer:

    def __init__(self):

        self.Wo = (
            np.random.randn(
                D_MODEL,
                VOCAB_SIZE
            ) * 0.02
        )

        self.dWo = np.zeros_like(self.Wo)

    def forward(self, X):

        self.X = X

        logits = self.X @ self.Wo

        return logits

    def backward(self, grad_output):

        self.dWo = (
            self.X.T @ grad_output
        )

        grad_input = (
            grad_output @ self.Wo.T
        )

        return grad_input