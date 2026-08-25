import numpy as np

from config import D_MODEL, HEAD_DIM
from functional.activations import softmax


class AttentionHead:

    def __init__(self):

      self.Wq = (
        np.random.randn(
            D_MODEL,
            HEAD_DIM
        ) * 0.02
    )

      self.Wk = (
        np.random.randn(
            D_MODEL,
            HEAD_DIM
        ) * 0.02
    )

      self.Wv = (
        np.random.randn(
            D_MODEL,
            HEAD_DIM
        ) * 0.02
    )

    # Gradient buffers

      self.dWq = np.zeros_like(self.Wq)
      self.dWk = np.zeros_like(self.Wk)
      self.dWv = np.zeros_like(self.Wv)

    def forward(self, X):

        self.X = X

        self.Q = X @ self.Wq

        self.K = X @ self.Wk

        self.V = X @ self.Wv

        self.scores = (
            self.Q @ self.K.T
        ) / np.sqrt(HEAD_DIM)

        self.attention_weights = softmax(self.scores)

        output = self.attention_weights @ self.V

        return output

    def backward(self, grad_output):

        # ==============================
        # Output = AttentionWeights @ V
        # ==============================

        grad_attention = (
            grad_output @ self.V.T
        )

        grad_V = (
            self.attention_weights.T @ grad_output
        )

        # ==============================
        # Softmax Backward
        # ==============================

        grad_scores = np.zeros_like(
            grad_attention
        )

        for i in range(len(self.attention_weights)):

            p = self.attention_weights[i]

            jacobian = (
                np.diag(p)
                -
                np.outer(p, p)
            )

            grad_scores[i] = (
                jacobian
                @ grad_attention[i]
            )

        # ==============================
        # Scaling Backward
        # ==============================

        grad_raw_scores = (
            grad_scores
            /
            np.sqrt(HEAD_DIM)
        )

        # ==============================
        # Raw Scores = Q @ K.T
        # ==============================

        grad_Q = (
            grad_raw_scores
            @
            self.K
        )

        grad_K = (
            grad_raw_scores.T
            @
            self.Q
        )

        # ==============================
        # Q = X @ Wq
        # ==============================

        self.dWq = (
            self.X.T
            @
            grad_Q
        )

        grad_X_from_Q = (
            grad_Q
            @
            self.Wq.T
        )

        # ==============================
        # K = X @ Wk
        # ==============================

        self.dWk = (
            self.X.T
            @
            grad_K
        )

        grad_X_from_K = (
            grad_K
            @
            self.Wk.T
        )

        # ==============================
        # V = X @ Wv
        # ==============================

        self.dWv = (
            self.X.T
            @
            grad_V
        )

        grad_X_from_V = (
            grad_V
            @
            self.Wv.T
        )

        # ==============================
        # Total gradient wrt X
        # ==============================

        grad_input = (
            grad_X_from_Q
            +
            grad_X_from_K
            +
            grad_X_from_V
        )

        return grad_input
    
