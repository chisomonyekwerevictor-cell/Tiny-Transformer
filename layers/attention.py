import numpy as np

from layers.attention_head import AttentionHead

from config import NUM_HEADS, D_MODEL


class MultiHeadAttention:

    def __init__(self):

      self.heads = [
        AttentionHead()
        for _ in range(NUM_HEADS)
    ]

      self.Wo = (
        np.random.randn(
            D_MODEL,
            D_MODEL
        ) * 0.02
    )

      self.dWo = np.zeros_like(
        self.Wo
    )

    def forward(self, X):

        self.X = X

        outputs = []

        for head in self.heads:

            outputs.append(
                head.forward(X)
            )

        self.combined = np.concatenate(
            outputs,
            axis=1
        )

        output = self.combined @ self.Wo

        return output
    



    def backward(self, grad_output):

    # Output projection
     self.dWo = (
        self.combined.T
        @
        grad_output
    )

     grad_combined = (
        grad_output
        @
        self.Wo.T
    )

    # Split gradients for each head
     head_gradients = np.split(
        grad_combined,
        NUM_HEADS,
        axis=1
    )

     grad_input = np.zeros_like(self.X)

    # Backpropagate through each head
     for head, grad in zip(
        self.heads,
        head_gradients
    ):

        grad_input += head.backward(grad)

     return grad_input