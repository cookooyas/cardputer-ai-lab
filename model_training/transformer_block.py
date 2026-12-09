from multi_head_attention import MultiHeadAttention
from feed_forward import FeedForwardNetwork

from layer_normalization import (
    LayerNormalization,
    residual_add
)


class TransformerBlock:

    def __init__(
        self,
        embedding_dim,
        num_heads,
        hidden_dim,
        seed=43
    ):

        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads,
            seed=seed
        )

        self.norm1 = LayerNormalization(
            embedding_dim
        )

        self.ffn = FeedForwardNetwork(
            embedding_dim,
            hidden_dim,
            seed=seed + 2
        )

        self.norm2 = LayerNormalization(
            embedding_dim
        )

    def forward(self, inputs):

        # 1. Multi-Head Attention
        _, attention_outputs = self.attention.forward(
            inputs,
            causal=True
        )

        # 2. Residual + Layer Normalization
        x = self.norm1.forward(
            residual_add(
                inputs,
                attention_outputs
            )
        )

        # 3. Feed Forward Network
        ffn_outputs = self.ffn.forward(x)

        # 4. Residual + Layer Normalization
        outputs = self.norm2.forward(
            residual_add(
                x,
                ffn_outputs
            )
        )

        return outputs

    @property
    def parameter_count(self):

        return (
            self.attention.parameter_count
            + self.norm1.parameter_count
            + self.ffn.parameter_count
            + self.norm2.parameter_count
        )