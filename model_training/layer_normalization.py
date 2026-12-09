import math


def residual_add(inputs, outputs):

    if len(inputs) != len(outputs):
        raise ValueError("Invalid token count")

    result = []

    for x, y in zip(inputs, outputs):

        if len(x) != len(y):
            raise ValueError("Invalid vector dimension")

        result.append([
            a + b
            for a, b in zip(x, y)
        ])

    return result


class LayerNormalization:

    def __init__(self, embedding_dim, epsilon=1e-5):

        if embedding_dim <= 0:
            raise ValueError("Invalid embedding dimension")

        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Invalid epsilon")

        self.embedding_dim = embedding_dim
        self.epsilon = epsilon

        # 학습 가능한 파라미터
        self.gamma = [1.0] * embedding_dim
        self.beta = [0.0] * embedding_dim

    def normalize(self, vector):

        if len(vector) != self.embedding_dim:
            raise ValueError("Invalid vector dimension")

        # 1. 평균 계산
        mean = sum(vector) / self.embedding_dim

        # 2. 분산 계산
        variance = sum(
            (value - mean) ** 2
            for value in vector
        ) / self.embedding_dim

        # 3. 표준편차 계산
        std = math.sqrt(
            variance + self.epsilon
        )

        # 4. 정규화 및 Gamma, Beta 적용
        return [
            self.gamma[i] * (value - mean) / std
            + self.beta[i]

            for i, value in enumerate(vector)
        ]

    def forward(self, token_vectors):

        return [
            self.normalize(vector)
            for vector in token_vectors
        ]

    @property
    def parameter_count(self):

        return 2 * self.embedding_dim