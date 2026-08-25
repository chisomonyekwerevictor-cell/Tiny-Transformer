import numpy as np

from config import D_MODEL, FFN_DIM
from functional.activations import gelu, gelu_derivative


class FeedForward:

    def __init__(self):

        self.W1 = (
            np.random.randn(
                D_MODEL,
                FFN_DIM
            ) * 0.02
        )

        self.W2 = (
            np.random.randn(
                FFN_DIM,
                D_MODEL
            ) * 0.02
        )

        # Gradient buffers
        self.dW1 = np.zeros_like(self.W1)
        self.dW2 = np.zeros_like(self.W2)

    def forward(self, X):

        self.X = X

        self.hidden = X @ self.W1

        self.activated = gelu(self.hidden)

        output = self.activated @ self.W2

        return output

    def backward(self, grad_output):

        self.dW2 = (
            self.activated.T @ grad_output
        )

        grad_activated = (
            grad_output @ self.W2.T
        )

        grad_hidden = (
            grad_activated *
            gelu_derivative(self.hidden)
        )

        self.dW1 = (
            self.X.T @ grad_hidden
        )

        grad_input = (
            grad_hidden @ self.W1.T
        )

        return grad_input