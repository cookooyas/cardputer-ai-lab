import math
import random


class QKVProjection:

    def __init__(self, embedding_dim, seed=43):

        if embedding_dim <= 0:
            raise ValueError("Invalid embedding dimension")

        self.embedding_dim = embedding_dim

        rng = random.Random(seed)

        # Xavier 초기화
        limit = math.sqrt(
            6.0 / (embedding_dim * 2)
        )

        def matrix():

            return [
                [
                    rng.uniform(-limit, limit)

                    for _ in range(embedding_dim)
                ]

                for _ in range(embedding_dim)
            ]

        # 각각 독립적인 학습 가능 가중치
        self.wq = matrix()
        self.wk = matrix()
        self.wv = matrix()

    @staticmethod
    def project(vector, weights):

        return [
            sum(
                value * weight

                for value, weight in zip(
                    vector,
                    row
                )
            )

            for row in weights
        ]

    def forward(self, token_vectors):

        queries = []
        keys = []
        values = []

        for vector in token_vectors:

            if len(vector) != self.embedding_dim:
                raise ValueError("Invalid vector dimension")

            queries.append(
                self.project(vector, self.wq)
            )

            keys.append(
                self.project(vector, self.wk)
            )

            values.append(
                self.project(vector, self.wv)
            )

        return queries, keys, values

    @property
    def parameter_count(self):

        return 3 * self.embedding_dim ** 2