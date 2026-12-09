import math
import random


class FeedForwardNetwork:

    def __init__(
        self,
        embedding_dim,
        hidden_dim,
        seed=45
    ):

        if embedding_dim <= 0 or hidden_dim <= 0:
            raise ValueError("Invalid dimension")

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        rng = random.Random(seed)

        def matrix(rows, cols):

            limit = math.sqrt(
                6.0 / (rows + cols)
            )

            return [
                [
                    rng.uniform(-limit, limit)
                    for _ in range(cols)
                ]
                for _ in range(rows)
            ]

        # Dense Layer 1: 차원 확장
        self.w1 = matrix(
            hidden_dim,
            embedding_dim
        )

        self.b1 = [0.0] * hidden_dim

        # Dense Layer 2: 차원 축소
        self.w2 = matrix(
            embedding_dim,
            hidden_dim
        )

        self.b2 = [0.0] * embedding_dim

    @staticmethod
    def dense(vector, weights, biases):

        return [
            sum(
                value * weight

                for value, weight in zip(
                    vector,
                    row
                )
            ) + bias

            for row, bias in zip(
                weights,
                biases
            )
        ]

    def forward_token(self, vector):

        if len(vector) != self.embedding_dim:
            raise ValueError("Invalid vector dimension")

        # 1. 차원 확장
        hidden = self.dense(
            vector,
            self.w1,
            self.b1
        )

        # 2. ReLU 활성화 함수
        hidden = [
            max(0.0, value)
            for value in hidden
        ]

        # 3. 차원 축소
        output = self.dense(
            hidden,
            self.w2,
            self.b2
        )

        return hidden, output

    def forward(self, token_vectors):

        outputs = []

        for vector in token_vectors:

            _, output = self.forward_token(
                vector
            )

            outputs.append(output)

        return outputs

    @property
    def parameter_count(self):

        return (
            self.embedding_dim * self.hidden_dim
            + self.hidden_dim
            + self.hidden_dim * self.embedding_dim
            + self.embedding_dim
        )