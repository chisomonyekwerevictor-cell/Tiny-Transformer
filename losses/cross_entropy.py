import numpy as np


class CrossEntropyLoss:

    def softmax(self, logits):

        logits = logits - np.max(
            logits,
            axis=-1,
            keepdims=True
        )

        exp_logits = np.exp(logits)

        return (
            exp_logits
            /
            exp_logits.sum(
                axis=-1,
                keepdims=True
            )
        )

    def forward(self, logits, targets):

        self.logits = logits

        self.targets = targets

        self.probabilities = self.softmax(
            logits
        )

        correct_probabilities = (
            self.probabilities[
                np.arange(len(targets)),
                targets
            ]
        )

        correct_probabilities = np.clip(
        correct_probabilities,
    1e-12,
    1.0
)

        loss = -np.log(correct_probabilities)
        return loss.mean()

    def backward(self):

        gradient = self.probabilities.copy()

        gradient[
            np.arange(len(self.targets)),
            self.targets
        ] -= 1

        gradient /= len(self.targets)

        return gradient