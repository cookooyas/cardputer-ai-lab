import math
import random

from embedding import Embedding
from positional_encoding import PositionalEncoding
from transformer_block import TransformerBlock
from feed_forward import FeedForwardNetwork

from sampling import (
    get_probabilities,
    sample_token
)


class TransformerLanguageModel:

    def __init__(
        self,
        vocab_size,
        embedding_dim=8,
        num_heads=2,
        hidden_dim=32,
        num_layers=2,
        context_size=32,
        seed=42
    ):

        if vocab_size <= 0:
            raise ValueError("Invalid vocabulary size")

        if num_layers <= 0:
            raise ValueError("Invalid layer count")

        if context_size <= 0:
            raise ValueError("Invalid context size")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.context_size = context_size

        # 1. Embedding
        self.embedding = Embedding(
            vocab_size,
            embedding_dim,
            seed=seed
        )

        # 2. Positional Encoding
        self.position_encoder = PositionalEncoding(
            embedding_dim
        )

        # 3. Transformer Blocks
        self.blocks = [
            TransformerBlock(
                embedding_dim,
                num_heads,
                hidden_dim,
                seed=seed + 1 + i * 4
            )

            for i in range(num_layers)
        ]

        # 4. Language Model Head
        rng = random.Random(
            seed + 1 + num_layers * 4
        )

        limit = math.sqrt(
            6.0 / (embedding_dim + vocab_size)
        )

        self.lm_head_weights = [
            [
                rng.uniform(-limit, limit)

                for _ in range(embedding_dim)
            ]

            for _ in range(vocab_size)
        ]

        self.lm_head_biases = [
            0.0
        ] * vocab_size

    def forward_hidden(self, token_ids):

        if not token_ids:
            raise ValueError("Empty input")

        if len(token_ids) > self.context_size:
            raise ValueError("Context size exceeded")

        # Embedding
        vectors = [
            self.embedding.lookup(token_id)

            for token_id in token_ids
        ]

        # Positional Encoding
        vectors = self.position_encoder.forward(
            vectors
        )

        # 모든 Transformer Block 순차 실행
        for block in self.blocks:

            vectors = block.forward(vectors)

        return vectors

    def forward(self, token_ids):

        vectors = self.forward_hidden(
            token_ids
        )

        # Language Model Head
        logits = [
            FeedForwardNetwork.dense(
                vector,
                self.lm_head_weights,
                self.lm_head_biases
            )

            for vector in vectors
        ]

        return logits

    def generate(
        self,
        prompt_ids,
        max_new_tokens,
        temperature=1.0,
        rng=None
    ):

        if not prompt_ids:
            raise ValueError("Empty prompt")

        if max_new_tokens < 0:
            raise ValueError("Invalid token count")

        if any(
            not 0 <= token_id < self.vocab_size
            for token_id in prompt_ids
        ):
            raise ValueError("Invalid token ID")

        generated = list(prompt_ids)

        for _ in range(max_new_tokens):

            # Context Window 범위 제한
            context = generated[
                -self.context_size:
            ]

            # Transformer 실행
            logits = self.forward(context)

            # 마지막 토큰의 예측 결과 사용
            probabilities = get_probabilities(
                logits[-1],
                temperature
            )

            # 다음 토큰 선택
            next_token = sample_token(
                probabilities,
                rng
            )

            generated.append(next_token)

        return generated

    @property
    def embedding_parameters(self):

        return (
            self.vocab_size
            * self.embedding_dim
        )

    @property
    def block_parameters(self):

        return sum(
            block.parameter_count
            for block in self.blocks
        )

    @property
    def lm_head_parameters(self):

        return (
            self.vocab_size * self.embedding_dim
            + self.vocab_size
        )

    @property
    def parameter_count(self):

        return (
            self.embedding_parameters
            + self.block_parameters
            + self.lm_head_parameters
        )