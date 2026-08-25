from layers.attention import MultiHeadAttention
from layers.feed_forward import FeedForward
from layers.layer_norm import LayerNorm


class TransformerBlock:

    def __init__(self):

        self.attention = MultiHeadAttention()

        self.layer_norm1 = LayerNorm()

        self.feed_forward = FeedForward()

        self.layer_norm2 = LayerNorm()

    def forward(self, X):

        # Save original input for first residual connection
        self.residual1 = X

        attention_output = self.attention.forward(X)

        X = self.residual1 + attention_output

        X = self.layer_norm1.forward(X)

        # Save input for second residual connection
        self.residual2 = X

        ffn_output = self.feed_forward.forward(X)

        X = self.residual2 + ffn_output

        X = self.layer_norm2.forward(X)

        return X
    
    def backward(self, grad_output):

    # -----------------------------
    # LayerNorm 2
    # -----------------------------

     grad = self.layer_norm2.backward(
        grad_output
    )

    # -----------------------------
    # Residual Connection 2
    # -----------------------------

     grad_residual = grad

     grad_ffn = self.feed_forward.backward(
        grad
    )

     grad = (
        grad_residual +
        grad_ffn
    )

    # -----------------------------
    # LayerNorm 1
    # -----------------------------

     grad = self.layer_norm1.backward(
        grad
    )

    # -----------------------------
    # Residual Connection 1
    # -----------------------------

     grad_residual = grad

     grad_attention = self.attention.backward(
        grad
    )

     grad = (
        grad_residual +
        grad_attention
    )

     return grad