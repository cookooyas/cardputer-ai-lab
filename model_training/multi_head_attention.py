import math
import random

from qkv_projection import QKVProjection
from self_attention import scaled_dot_product_attention


class MultiHeadAttention:

    def __init__(self, embedding_dim, num_heads, seed=43):

        if embedding_dim <= 0 or num_heads <= 0:
            raise ValueError("Invalid dimension or head count")

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by head count"
            )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # 기존 QKV Projection 재사용
        self.qkv = QKVProjection(
            embedding_dim,
            seed
        )

        # Output Projection 가중치
        rng = random.Random(seed + 1)

        limit = math.sqrt(
            6.0 / (embedding_dim * 2)
        )

        self.wo = [
            [
                rng.uniform(-limit, limit)
                for _ in range(embedding_dim)
            ]
            for _ in range(embedding_dim)
        ]

    def forward(self, token_vectors, causal=True):

        # 1. 전체 QKV 생성
        queries, keys, values = self.qkv.forward(
            token_vectors
        )

        count = len(token_vectors)

        # Head별 Attention 결과
        head_weights = []

        # Head 출력 결합 공간
        combined = [
            []
            for _ in range(count)
        ]

        # 2. Head별 Attention 실행
        for head in range(self.num_heads):

            start = head * self.head_dim
            end = start + self.head_dim

            head_queries = [
                vector[start:end]
                for vector in queries
            ]

            head_keys = [
                vector[start:end]
                for vector in keys
            ]

            head_values = [
                vector[start:end]
                for vector in values
            ]

            _, weights, outputs = (
                scaled_dot_product_attention(
                    head_queries,
                    head_keys,
                    head_values,
                    causal=causal
                )
            )

            head_weights.append(weights)

            # 3. 각 Head의 출력 연결
            for i in range(count):

                combined[i].extend(outputs[i])

        # 4. Output Projection
        outputs = [
            self.qkv.project(vector, self.wo)

            for vector in combined
        ]

        return head_weights, outputs

    @property
    def parameter_count(self):

        return 4 * self.embedding_dim ** 2