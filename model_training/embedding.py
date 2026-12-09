import random


class Embedding:

    def __init__(self, vocab_size, embedding_dim, seed=42):

        if vocab_size <= 0 or embedding_dim <= 0:
            raise ValueError("Invalid embedding shape")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        rng = random.Random(seed)

        # 학습 가능한 Embedding Table
        self.weights = [
            [
                rng.uniform(-0.1, 0.1)
                for _ in range(embedding_dim)
            ]
            for _ in range(vocab_size)
        ]

        self.zero_grad()

    def zero_grad(self):

        self.gradients = [
            [0.0] * self.embedding_dim
            for _ in range(self.vocab_size)
        ]

    def lookup(self, token_id):

        if not 0 <= token_id < self.vocab_size:
            raise ValueError("Invalid token ID")

        return self.weights[token_id][:]

    def forward(self, token_ids):

        output = []

        for token_id in token_ids:

            vector = self.lookup(token_id)

            output.extend(vector)

        return output

    def backward(self, token_ids, output_gradients):

        expected_size = (
            len(token_ids) * self.embedding_dim
        )

        if len(output_gradients) != expected_size:
            raise ValueError("Invalid gradient size")

        for position, token_id in enumerate(token_ids):

            if not 0 <= token_id < self.vocab_size:
                raise ValueError("Invalid token ID")

            offset = position * self.embedding_dim

            for i in range(self.embedding_dim):

                self.gradients[token_id][i] += (
                    output_gradients[offset + i]
                )

    def step(self, learning_rate):

        for row in range(self.vocab_size):

            for col in range(self.embedding_dim):

                self.weights[row][col] -= (
                    learning_rate
                    * self.gradients[row][col]
                )