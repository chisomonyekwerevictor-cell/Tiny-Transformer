import numpy as np

from config import HEAD_DIM


def softmax(scores):

    scores = scores - np.max(
        scores,
        axis=1,
        keepdims=True
    )

    exp_scores = np.exp(scores)

    return exp_scores / exp_scores.sum(
        axis=1,
        keepdims=True
    )

def gelu_derivative(x):

    tanh_term = np.tanh(
        np.sqrt(2 / np.pi) *
        (
            x + 0.044715 * x**3
        )
    )

    sech2 = 1 - tanh_term**2

    term1 = 0.5 * (1 + tanh_term)

    term2 = (
        0.5
        * x
        * sech2
        * np.sqrt(2 / np.pi)
        * (1 + 3 * 0.044715 * x**2)
    )

    return term1 + term2


def gelu(x):

    return 0.5 * x * (
        1 + np.tanh(
            np.sqrt(2 / np.pi) *
            (
                x + 0.044715 * x**3
            )
        )
    )





    