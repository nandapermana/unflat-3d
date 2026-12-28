# Author: nandapermana
"""Stand-in for the flash-attn package: same call, done by PyTorch's built-in attention (no CUDA build tools needed).
The SkinTokens code imports this name first, so none of its attention files need editing."""
import torch.nn.functional as F


def flash_attn_func(q, k, v, *_, causal=False, **__):
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))          # (batch, length, heads, dim) -> (batch, heads, length, dim)
    if q.shape[1] != k.shape[1]:
        r = q.shape[1] // k.shape[1]; k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
    return F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), is_causal=causal).transpose(1, 2).contiguous(), None
