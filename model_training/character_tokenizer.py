class CharacterTokenizer:

    def __init__(self, text):

        self.vocab = sorted(set(text))

        if not self.vocab:
            raise ValueError("Vocabulary is empty")

        self.char_to_id = {
            char: index
            for index, char in enumerate(self.vocab)
        }

        self.id_to_char = {
            index: char
            for index, char in enumerate(self.vocab)
        }

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode(self, text):

        return [
            self.char_to_id[char]
            for char in text
        ]

    def decode(self, token_ids):

        return "".join(
            self.id_to_char[token_id]
            for token_id in token_ids
        )