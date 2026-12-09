import math


class PositionalEncoding:

    def __init__(self, embedding_dim):

        if embedding_dim <= 0 or embedding_dim % 2 != 0:
            raise ValueError("Embedding dimension must be positive and even")

        self.embedding_dim = embedding_dim

    def vector(self, position):

        if position < 0:
            raise ValueError("Invalid position")

        result = []

        for i in range(0, self.embedding_dim, 2):

            angle = position / (
                10000.0 ** (i / self.embedding_dim)
            )

            result.append(math.sin(angle))
            result.append(math.cos(angle))

        return result

    def forward(self, token_vectors, start_position=0):

        if start_position < 0:
            raise ValueError("Invalid start position")

        result = []

        for i, token_vector in enumerate(token_vectors):

            if len(token_vector) != self.embedding_dim:
                raise ValueError("Invalid vector dimension")

            position = start_position + i

            position_vector = self.vector(position)

            combined = [
                token + pos
                for token, pos in zip(
                    token_vector,
                    position_vector
                )
            ]

            result.append(combined)

        return result