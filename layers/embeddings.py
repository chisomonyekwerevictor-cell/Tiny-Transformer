import numpy as np

from config import VOCAB_SIZE
from config import D_MODEL


class Embedding:

    def __init__(self):

        self.W = (
            np.random.randn(
                VOCAB_SIZE,
                D_MODEL
            ) * 0.02
        )

        self.dW = np.zeros_like(self.W)

    def forward(self, token_ids):

        self.token_ids = token_ids

        return self.W[token_ids]

    def backward(self, grad_output):

        # dW has already been cleared by optimizer.zero_grad()

        for i, token in enumerate(self.token_ids):

            self.dW[token] += grad_output[i]

        return None