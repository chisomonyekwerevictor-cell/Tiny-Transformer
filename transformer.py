from tokenizer import Tokenizer

from vocabulary import vocab, id_to_word

from layers.embeddings import Embedding
from layers.position_embedding import PositionEmbedding
from layers.transformer_block import TransformerBlock

from config import NUM_BLOCKS


class TinyTransformer:

    def __init__(self):

        self.tokenizer = Tokenizer(
            vocab,
            id_to_word
        )

        self.embedding = Embedding()

        self.position = PositionEmbedding()

        self.blocks = [
    TransformerBlock()
    for _ in range(NUM_BLOCKS)
]

    def forward(self, text):

        token_ids = self.tokenizer.encode(text)

        word_embeddings = self.embedding.forward(
            token_ids
        )

        position_embeddings = self.position.forward(
            len(token_ids)
        )

        X = word_embeddings + position_embeddings

        for block in self.blocks:

            X = block.forward(X)

        return X

    def backward(self, grad_output):

        grad = grad_output

        # Reverse through transformer blocks
        for block in reversed(self.blocks):

            grad = block.backward(grad)

        # Split the gradient from the embedding addition
        grad_word = grad
        grad_position = grad

        # Backpropagate through the embedding layers
        self.embedding.backward(
            grad_word
        )

        grad_position = self.position.backward(
    grad_position
)