import re


class Tokenizer:

    def __init__(self, vocab, id_to_word):

        self.vocab = vocab

        self.id_to_word = id_to_word

    def normalize(self, text):

        return text.lower()

    def clean(self, text):

        return re.sub(
            r"[^a-zA-Z0-9\s]",
            "",
            text
        )

    def split(self, text):

        return text.split()

    def lookup(self, words):

        token_ids = []

        for word in words:

            token_id = self.vocab.get(
                word,
                self.vocab["<UNK>"]
            )

            token_ids.append(token_id)

        return token_ids

    def encode(self, text):

        text = self.normalize(text)

        text = self.clean(text)

        words = self.split(text)

        token_ids = self.lookup(words)

        return token_ids

    def decode(self, token_ids):

        words = []

        for token_id in token_ids:

            words.append(
                self.id_to_word[token_id]
            )

        return " ".join(words)