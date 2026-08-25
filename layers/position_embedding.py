import numpy as np

from config import MAX_SEQUENCE_LENGTH, D_MODEL


class PositionEmbedding:

    def __init__(self):

        self.W = (
            np.random.randn(
                MAX_SEQUENCE_LENGTH,
                D_MODEL
            ) * 0.02
        )

        self.dW = np.zeros_like(self.W)

    def forward(self, sequence_length):

        self.positions = np.arange(sequence_length)

        return self.W[self.positions]

    def backward(self, grad_output):

        # dW has already been cleared by optimizer.zero_grad()

        for i, position in enumerate(self.positions):

            self.dW[position] += grad_output[i]

        return None