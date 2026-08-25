from transformer import TinyTransformer
from layers.output import OutputLayer
from losses.cross_entropy import CrossEntropyLoss
from training.optimizer import SGD


class Trainer:

    def __init__(self, learning_rate):

        self.transformer = TinyTransformer()

        self.output_layer = OutputLayer()

        self.criterion = CrossEntropyLoss()

        self.optimizer = SGD(learning_rate)

    def train_step(self, text, targets):

        # Clear old gradients
        self.optimizer.zero_grad(
            self.transformer,
            self.output_layer
        )

        # Forward pass
        hidden = self.transformer.forward(text)

        logits = self.output_layer.forward(hidden)

        loss = self.criterion.forward(
            logits,
            targets
        )

        # Backward pass
        grad = self.criterion.backward()

        grad = self.output_layer.backward(grad)

        self.transformer.backward(grad)

        # Update parameters
        self.optimizer.step(
            self.transformer,
            self.output_layer
        )

        return loss