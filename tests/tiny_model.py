import sys
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_moe.config import TextConfig, ModelConfig
from mlx_vlm.models.qwen4_exp.language import LanguageModel

def tiny(ple=True, seed=0):
    mx.random.seed(seed)
    n=12
    cfg=TextConfig(model_type="qwen4_moe_text", hidden_size=64, num_hidden_layers=n, num_attention_heads=4,
        num_key_value_heads=1, head_dim=16, linear_num_value_heads=4, linear_num_key_heads=2,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4, num_experts=8,
        num_experts_per_tok=2, shared_expert_intermediate_size=32, moe_intermediate_size=32,
        rms_norm_eps=1e-6, vocab_size=512, max_position_embeddings=4096, hc_count=4, hc_lowrank=16,
        layer_types=(["linear_attention"]*3+["full_attention"])*(n//4), ple_layer_ids=[2] if ple else [],
        ngram_vocab_size_base=4096, split_ngram_parts=4, indexer_head_dim=16, indexer_budget=64,
        hidden_act="silu", eos_token_id=7)
    mc=ModelConfig(text_config=cfg)
    lm=LanguageModel(cfg, mc)
    # randomise all params a bit more than default init so differences show
    import mlx.utils as mu
    params=mu.tree_map(lambda p: p + 0.02*mx.random.normal(p.shape).astype(p.dtype) if p.dtype in (mx.float32,mx.bfloat16,mx.float16) else p, lm.parameters())
    lm.update(params); mx.eval(lm.parameters())
    return lm
if __name__=="__main__":
    lm=tiny(); c=lm.make_cache()
    out=lm(mx.array([[1,2,3,4,5]]), cache=c); print(out.logits.shape)
