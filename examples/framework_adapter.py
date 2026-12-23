"""Framework-neutral adapter: translate metadata at the boundary only."""
from dataclasses import dataclass
from flashmoe import AttentionConfig, flash_attention_varlen
from flashmoe.moe import GroupedGemmConfig, moe_swiglu


@dataclass(frozen=True)
class AdapterConfig:
    attention: AttentionConfig = AttentionConfig()
    moe: GroupedGemmConfig = GroupedGemmConfig()


class ModelRunnerAdapter:
    def __init__(self):
        self.config = AdapterConfig()

    def attention(self, q, k, v, batch_metadata, *, causal=True):
        # A real runner supplies these fields from its paged request scheduler.
        return flash_attention_varlen(
            q, k, v,
            batch_metadata.cu_seqlens_q,
            batch_metadata.cu_seqlens_k,
            batch_metadata.max_seqlen_q,
            batch_metadata.max_seqlen_k,
            causal=causal,
            backend="triton",
            config=self.config.attention,
            validate_metadata=False,  # Trusted runner metadata; no hidden sync.
        )

    def moe(self, x, topk_ids, topk_weights, expert_weights):
        w1, w2, w3 = expert_weights  # Already [E,I,H], [E,H,I], [E,I,H].
        return moe_swiglu(
            x, topk_ids, topk_weights, w1, w2, w3,
            backend="triton", deterministic=True, config=self.config.moe,
        )
