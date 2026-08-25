import numpy as np

from config import D_MODEL



class LayerNorm:

    def __init__(self,  eps=1e-6):

        self.eps = eps

        self.gamma = np.ones(D_MODEL)
        self.beta = np.zeros(D_MODEL)

# Gradient buffers
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)

    def forward(self, X):

        self.X = X

        self.mean = np.mean(
            X,
            axis=-1,
            keepdims=True
        )

        self.centered = X - self.mean

        self.variance = np.mean(
            self.centered ** 2,
            axis=-1,
            keepdims=True
        )

        self.std = np.sqrt(
            self.variance + self.eps
        )

        self.normalized = self.centered / self.std

        output = (
            self.gamma * self.normalized
            + self.beta
        )

        return output

    def backward(self, grad_output):

        N, D = self.X.shape

        # Gradients for trainable parameters
        self.dbeta = np.sum(
            grad_output,
            axis=0
        )

        self.dgamma = np.sum(
            grad_output * self.normalized,
            axis=0
        )

        # Gradient through gamma
        grad_normalized = grad_output * self.gamma

        # Gradient w.r.t variance
        grad_variance = np.sum(
            grad_normalized
            * self.centered
            * (-0.5)
            * (self.variance + self.eps) ** (-1.5),
            axis=-1,
            keepdims=True
        )

        # Gradient w.r.t mean
        grad_mean = (
            np.sum(
                grad_normalized * (-1 / self.std),
                axis=-1,
                keepdims=True
            )
            +
            grad_variance
            * np.mean(
                -2 * self.centered,
                axis=-1,
                keepdims=True
            )
        )

        # Gradient w.r.t input
        grad_input = (
            grad_normalized / self.std
            +
            grad_variance
            * 2
            * self.centered
            / D
            +
            grad_mean
            / D
        )

        return grad_input