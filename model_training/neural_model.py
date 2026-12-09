import math
import random

from embedding import Embedding
from softmax import softmax
from cross_entropy import cross_entropy


class NeuralLanguageModel:

    def __init__(
        self,
        vocab_size,
        context_size=3,
        embedding_dim=4,
        hidden_size=16,
        seed=42
    ):

        self.vocab_size = vocab_size
        self.context_size = context_size
        self.hidden_size = hidden_size

        self.input_size = context_size * embedding_dim

        # Embedding Layer
        self.embedding = Embedding(
            vocab_size,
            embedding_dim,
            seed
        )

        rng = random.Random(seed + 1)

        # 가중치 행렬 초기화
        def matrix(rows, cols):

            limit = math.sqrt(6.0 / (rows + cols))

            return [
                [
                    rng.uniform(-limit, limit)
                    for _ in range(cols)
                ]
                for _ in range(rows)
            ]

        # Hidden Layer
        self.w1 = matrix(
            hidden_size,
            self.input_size
        )

        self.b1 = [0.0] * hidden_size

        # Output Layer
        self.w2 = matrix(
            vocab_size,
            hidden_size
        )

        self.b2 = [0.0] * vocab_size

    @staticmethod
    def dense(x, weights, biases):

        return [
            sum(
                w * v
                for w, v in zip(row, x)
            ) + b

            for row, b in zip(weights, biases)
        ]

    def forward(self, context):

        if len(context) != self.context_size:
            raise ValueError("Invalid context size")

        # 1. Embedding
        x = self.embedding.forward(context)

        # 2. Hidden Layer
        h = [
            math.tanh(v)
            for v in self.dense(
                x,
                self.w1,
                self.b1
            )
        ]

        # 3. Output Layer
        logits = self.dense(
            h,
            self.w2,
            self.b2
        )

        return x, h, logits

    def evaluate(self, examples):

        return sum(
            cross_entropy(
                self.forward(x)[2],
                y
            )
            for x, y in examples
        ) / len(examples)

    def train_epoch(self, examples, learning_rate):

        self.embedding.zero_grad()

        g1 = [
            [0.0] * self.input_size
            for _ in self.w1
        ]

        g2 = [
            [0.0] * self.hidden_size
            for _ in self.w2
        ]

        gb1 = [0.0] * self.hidden_size
        gb2 = [0.0] * self.vocab_size

        for context, target in examples:

            # Forward
            x, h, logits = self.forward(context)

            # Softmax + Cross Entropy Gradient
            dz2 = softmax(logits)
            dz2[target] -= 1.0

            # Output Layer Backward
            dh = [0.0] * self.hidden_size

            for i, grad in enumerate(dz2):

                gb2[i] += grad

                for j in range(self.hidden_size):

                    g2[i][j] += grad * h[j]

                    dh[j] += self.w2[i][j] * grad

            # Hidden Layer Backward
            dx = [0.0] * self.input_size

            for i in range(self.hidden_size):

                grad = dh[i] * (1.0 - h[i] ** 2)

                gb1[i] += grad

                for j in range(self.input_size):

                    g1[i][j] += grad * x[j]

                    dx[j] += self.w1[i][j] * grad

            # Embedding Backward
            self.embedding.backward(context, dx)

        # Gradient 평균
        rate = learning_rate / len(examples)

        # Dense Layer 가중치 갱신
        for weights, biases, gw, gb in (
            (self.w1, self.b1, g1, gb1),
            (self.w2, self.b2, g2, gb2)
        ):

            for i in range(len(weights)):

                biases[i] -= rate * gb[i]

                for j in range(len(weights[i])):

                    weights[i][j] -= rate * gw[i][j]

        # Embedding 가중치 갱신
        self.embedding.step(rate)

        return self.evaluate(examples)