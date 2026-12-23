"""FlashMoE Lab: readable baselines first, measured optimizations second."""
from .attention import AttentionConfig, flash_attention, flash_attention_varlen
from .moe import GroupedGemmConfig, moe_swiglu, topk_router

__version__ = "0.1.0"
__all__ = [
    "AttentionConfig", "GroupedGemmConfig", "flash_attention",
    "flash_attention_varlen", "moe_swiglu", "topk_router",
]
