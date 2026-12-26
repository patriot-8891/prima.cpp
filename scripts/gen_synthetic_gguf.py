#!/usr/bin/env python3
"""Generate tiny synthetic GGUF models for validating prima.cpp arch support.

Usage: python3 gen_synthetic_gguf.py <arch> <out.gguf>
Supported archs: qwen3moe, qwen3, qwen2, qwen2moe, qwen, rwkv6qwen2, gemma3

Uses only numpy + the repo's gguf-py (torch-free). Weights are small random
values; tokenizer is a byte-level BPE (256 byte tokens, no merges) with the
"qwen2" pre-tokenizer. Purpose: run the same GGUF on the fork and on a
reference llama.cpp build (e.g. /usr/bin/llama-cli) and compare outputs at
temp 0 — matching tokens mean the graph/loaders are correct.
"""
import os
import sys
import types

# gguf-py imports sentencepiece at module level (only needed for SPM vocab);
# stub it out before import.
spm = types.ModuleType('sentencepiece')
spm.SentencePieceProcessor = object
sys.modules.setdefault('sentencepiece', spm)

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_repo_root, 'gguf-py'))

import numpy as np
import gguf


# --- gpt2 byte-level token strings (same mapping as llama.cpp unicode.cpp) ---
def byte_tokens():
    tokens = []
    for ch in range(0x21, 0x7E + 1):
        tokens.append(chr(ch))
    for ch in range(0xA1, 0xAC + 1):
        tokens.append(chr(ch))
    for ch in range(0xAE, 0xFF + 1):
        tokens.append(chr(ch))
    n = 0
    for ch in range(256):
        if ch < 0x21 or (0x7E < ch < 0xA1) or ch == 0xAD:
            tokens.append(chr(256 + n))
            n += 1
    assert len(tokens) == 256
    return tokens


def rnd(shape, scale=0.02):
    return (np.random.default_rng(42).standard_normal(shape) * scale).astype(np.float32)


def write_model(out, arch, h, tensors, embd_f16=False, extra_kv=None):
    w = gguf.GGUFWriter(out, arch)
    w.add_name(f'synthetic-{arch}')
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)

    w.add_context_length(512)
    w.add_embedding_length(h['n_embd'])
    w.add_block_count(h['n_layer'])
    w.add_head_count(h['n_head'])
    w.add_head_count_kv(h['n_head_kv'])
    w.add_key_length(h['head_dim'])
    w.add_value_length(h['head_dim'])
    w.add_feed_forward_length(h.get('n_ff', 64))
    w.add_rope_freq_base(h.get('freq_base', 10000.0))
    w.add_rope_dimension_count(h['head_dim'])
    w.add_layer_norm_rms_eps(1e-6)
    if h.get('n_expert'):
        w.add_expert_count(h['n_expert'])
        w.add_expert_used_count(h['n_expert_used'])
        w.add_expert_feed_forward_length(h['n_ff_exp'])
    if h.get('n_ff_shexp'):
        w.add_expert_shared_feed_forward_length(h['n_ff_shexp'])
    # arch-specific raw KV overrides, e.g. ('gemma3.rope.freq_base_swa', 10000.0)
    for key, val in (extra_kv or []):
        if isinstance(val, bool):
            w.add_bool(key, val)
        elif isinstance(val, list):
            w.add_array(key, val)
        elif isinstance(val, float):
            w.add_float32(key, val)
        else:
            w.add_uint32(key, val)


    # tokenizer: byte-level BPE, no merges, qwen2 pre-tokenizer
    toks = byte_tokens() + ['<|im_end|>', '<|endoftext|>']
    types_ = [gguf.TokenType.NORMAL] * 256 + [gguf.TokenType.CONTROL] * 2
    w.add_tokenizer_model('gpt2')
    w.add_tokenizer_pre('qwen2')
    w.add_token_list(toks)
    w.add_token_types(types_)
    w.add_token_merges([chr(256) + ' ' + chr(256)])  # dummy merge, unreachable in ASCII prompts
    w.add_eos_token_id(257)   # <|im_end|>

    for name, arr in tensors:
        a = np.ascontiguousarray(arr)
        is_elementwise = name.endswith('norm.weight') or name.endswith('.bias') or name.endswith('.ssm_a')
        # real qwen35 GGUFs store the conv kernel and the decay vector in F32
        # (upstream ggml_ssm_conv / the mul below require F32 inputs)
        is_ssm_f32 = 'ssm_conv1d' in name or 'ssm_a' in name
        keep_f32 = is_elementwise or is_ssm_f32 or (not embd_f16 and (name.startswith('token_embd') or name == 'output.weight'))
        if not keep_f32:
            a = a.astype(np.float16)  # non-embedding tensors are F16 by default
        w.add_tensor(name, a)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f'wrote {out}: {len(tensors)} tensors, n_vocab={len(toks)}')


def gen_qwen3moe(out, embd_f16=False):
    h = dict(n_layer=2, n_embd=64, n_head=8, n_head_kv=2, head_dim=8,
             n_expert=4, n_expert_used=2, n_ff_exp=64)
    E, HKV, D = h['n_embd'], h['n_head_kv'], h['head_dim']
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1)),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.attn_q.weight', rnd((h['n_head'] * D, E))),
            (f'blk.{i}.attn_k.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_v.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
            (f'blk.{i}.attn_q_norm.weight', rnd((D,), 0.1)),
            (f'blk.{i}.attn_k_norm.weight', rnd((D,), 0.1)),
            (f'blk.{i}.ffn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.ffn_gate_inp.weight', rnd((h['n_expert'], E))),
            (f'blk.{i}.ffn_gate_exps.weight', rnd((h['n_expert'], h['n_ff_exp'], E))),
            (f'blk.{i}.ffn_down_exps.weight', rnd((h['n_expert'], E, h['n_ff_exp']))),
            (f'blk.{i}.ffn_up_exps.weight', rnd((h['n_expert'], h['n_ff_exp'], E))),
        ]
    write_model(out, 'qwen3moe', h, t, embd_f16)


def gen_qwen3(out, embd_f16=False):
    h = dict(n_layer=2, n_embd=64, n_head=8, n_head_kv=2, head_dim=8, n_ff=64)
    E, HKV, D = h['n_embd'], h['n_head_kv'], h['head_dim']
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1)),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.attn_q.weight', rnd((h['n_head'] * D, E))),
            (f'blk.{i}.attn_k.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_v.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
            (f'blk.{i}.attn_q_norm.weight', rnd((D,), 0.1)),
            (f'blk.{i}.attn_k_norm.weight', rnd((D,), 0.1)),
            (f'blk.{i}.ffn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.ffn_gate.weight', rnd((h['n_ff'], E))),
            (f'blk.{i}.ffn_down.weight', rnd((E, h['n_ff']))),
            (f'blk.{i}.ffn_up.weight', rnd((h['n_ff'], E))),
        ]
    write_model(out, 'qwen3', h, t, embd_f16)


def gen_qwen2_common(out, arch, moe, embd_f16=False):
    h = dict(n_layer=2, n_embd=64, n_head=8, n_head_kv=2, head_dim=8, n_ff=64)
    if moe:
        h.update(n_expert=4, n_expert_used=2, n_ff_exp=64, n_ff_shexp=64)
    E, HKV, D = h['n_embd'], h['n_head_kv'], h['head_dim']
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1)),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.attn_q.weight', rnd((h['n_head'] * D, E))),
            (f'blk.{i}.attn_k.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_v.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
            (f'blk.{i}.attn_q.bias', rnd((h['n_head'] * D,), 0.1)),
            (f'blk.{i}.attn_k.bias', rnd((HKV * D,), 0.1)),
            (f'blk.{i}.attn_v.bias', rnd((HKV * D,), 0.1)),
            (f'blk.{i}.ffn_norm.weight', rnd((E,), 0.1)),
        ]
        if moe:
            t += [
                (f'blk.{i}.ffn_gate_inp.weight', rnd((h['n_expert'], E))),
                (f'blk.{i}.ffn_gate_exps.weight', rnd((h['n_expert'], h['n_ff_exp'], E))),
                (f'blk.{i}.ffn_down_exps.weight', rnd((h['n_expert'], E, h['n_ff_exp']))),
                (f'blk.{i}.ffn_up_exps.weight', rnd((h['n_expert'], h['n_ff_exp'], E))),
                (f'blk.{i}.ffn_gate_inp_shexp.weight', rnd((E,))),
                (f'blk.{i}.ffn_gate_shexp.weight', rnd((h['n_ff_shexp'], E))),
                (f'blk.{i}.ffn_up_shexp.weight', rnd((h['n_ff_shexp'], E))),
                (f'blk.{i}.ffn_down_shexp.weight', rnd((E, h['n_ff_shexp']))),
            ]
        else:
            t += [
                (f'blk.{i}.ffn_gate.weight', rnd((h['n_ff'], E))),
                (f'blk.{i}.ffn_down.weight', rnd((E, h['n_ff']))),
                (f'blk.{i}.ffn_up.weight', rnd((h['n_ff'], E))),
            ]
    write_model(out, arch, h, t, embd_f16)


def gen_qwen(out, embd_f16=False):
    # Qwen v1 is multi-head (MHA): K/V are n_embd wide, matching the fused qkv
    h = dict(n_layer=2, n_embd=64, n_head=8, n_head_kv=8, head_dim=8, n_ff=64)
    E, D = h['n_embd'], h['head_dim']
    n_ff_half = h['n_ff'] // 2  # qwen v1 loader uses n_ff/2 shapes
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1)),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.attn_qkv.weight', rnd((3 * E, E))),
            (f'blk.{i}.attn_qkv.bias', rnd((3 * E,), 0.1)),
            (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
            (f'blk.{i}.ffn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.ffn_gate.weight', rnd((n_ff_half, E))),
            (f'blk.{i}.ffn_down.weight', rnd((E, n_ff_half))),
            (f'blk.{i}.ffn_up.weight', rnd((n_ff_half, E))),
        ]
    write_model(out, 'qwen', h, t, embd_f16)


def gen_rwkv6qwen2(out, embd_f16=False):
    # RWKV6-Qwen2 (qrwkv/gated-linear-attn variant: no time_mix_first, no ln,
    # fused lerp, token_shift_count=1). Reference: upstream rwkv6qwen2.cpp.
    E = 64
    h = dict(n_layer=2, n_embd=E, n_head=2, n_head_kv=2, head_size=32,
             n_ff=64, tme=16, tde=8, head_dim=8)
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1)),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.time_mix_w1.weight', rnd((h['tme'] * 5, E))),
            (f'blk.{i}.time_mix_w2.weight', rnd((5, E, h['tme']))),
            (f'blk.{i}.time_mix_lerp_x.weight', rnd((E,), 0.1)),
            (f'blk.{i}.time_mix_lerp_fused.weight', rnd((5, 1, 1, E), 0.1)),
            (f'blk.{i}.time_mix_decay.weight', rnd((E,), 0.1)),
            (f'blk.{i}.time_mix_decay_w1.weight', rnd((h['tde'], E))),
            (f'blk.{i}.time_mix_decay_w2.weight', rnd((E, h['tde']))),
            (f'blk.{i}.time_mix_key.weight', rnd((E, E))),
            (f'blk.{i}.time_mix_value.weight', rnd((E, E))),
            (f'blk.{i}.time_mix_receptance.weight', rnd((E, E))),
            (f'blk.{i}.time_mix_gate.weight', rnd((E, E))),
            (f'blk.{i}.time_mix_output.weight', rnd((E, E))),
            (f'blk.{i}.ffn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.ffn_gate.weight', rnd((h['n_ff'], E))),
            (f'blk.{i}.ffn_down.weight', rnd((E, h['n_ff']))),
            (f'blk.{i}.ffn_up.weight', rnd((h['n_ff'], E))),
        ]
    w = gguf.GGUFWriter(out, 'rwkv6qwen2')
    w.add_name('synthetic-rwkv6qwen2')
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    w.add_context_length(512)
    w.add_embedding_length(E)
    w.add_block_count(h['n_layer'])
    w.add_head_count(h['n_head'])
    w.add_head_count_kv(h['n_head_kv'])
    w.add_feed_forward_length(h['n_ff'])
    w.add_wkv_head_size(h['head_size'])
    w.add_time_mix_extra_dim(h['tme'])
    w.add_time_decay_extra_dim(h['tde'])
    w.add_rescale_every_n_layers(0)
    w.add_key_value('rwkv6qwen2.token_shift_count', 1, gguf.GGUFValueType.UINT32)
    w.add_layer_norm_rms_eps(1e-6)
    toks = byte_tokens() + ['<|im_end|>', '<|endoftext|>']
    types_ = [gguf.TokenType.NORMAL] * 256 + [gguf.TokenType.CONTROL] * 2
    w.add_tokenizer_model('gpt2')
    w.add_tokenizer_pre('qwen2')
    w.add_token_list(toks)
    w.add_token_types(types_)
    w.add_token_merges([chr(256) + ' ' + chr(256)])
    w.add_eos_token_id(257)
    for name, arr in t:
        a = np.ascontiguousarray(arr)
        keep_f32 = a.ndim == 1 or name.endswith('norm.weight') or name.endswith('lerp_fused.weight') or (not embd_f16 and (name.startswith('token_embd') or name == 'output.weight'))
        if not keep_f32:
            a = a.astype(np.float16)
        w.add_tensor(name, a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f'wrote {out}: {len(t)} tensors')


def gen_gemma3(out, embd_f16=False):
    # 6 layers so that the pattern-6 (5 local + 1 global) hybrid SWA is
    # exercised: layers 0..4 use the sliding window, layer 5 is global.
    # Mirrors the real gemma3 GGUF: norm weights carry the +1.0 Gemma3RMSNorm
    # shift baked in by the conversion, SWA layers use their own rope base.
    h = dict(n_layer=6, n_embd=64, n_head=8, n_head_kv=2, head_dim=8, n_ff=128,
             freq_base=1000000.0)
    E, HKV, D = h['n_embd'], h['n_head_kv'], h['head_dim']
    # Gemma3RMSNorm: conversion adds 1.0 to every *.norm.weight value
    def nrnd(shape):
        return rnd(shape, 0.1) + 1.0
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', nrnd((E,))),
         ('output.weight', rnd((258, E)))]
    for i in range(h['n_layer']):
        t += [
            (f'blk.{i}.attn_norm.weight', nrnd((E,))),
            (f'blk.{i}.attn_q.weight', rnd((h['n_head'] * D, E))),
            (f'blk.{i}.attn_k.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_v.weight', rnd((HKV * D, E))),
            (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
            (f'blk.{i}.attn_q_norm.weight', nrnd((D,))),
            (f'blk.{i}.attn_k_norm.weight', nrnd((D,))),
            (f'blk.{i}.post_attention_norm.weight', nrnd((E,))),
            (f'blk.{i}.ffn_norm.weight', nrnd((E,))),
            (f'blk.{i}.ffn_gate.weight', rnd((h['n_ff'], E))),
            (f'blk.{i}.ffn_down.weight', rnd((E, h['n_ff']))),
            (f'blk.{i}.ffn_up.weight', rnd((h['n_ff'], E))),
            (f'blk.{i}.post_ffw_norm.weight', nrnd((E,))),
        ]
    extra_kv = [
        ('gemma3.attention.sliding_window', 32),
        # one bool per layer: True = sliding attention (upstream conversion writes
        # the layer_types array; layers 0..4 are local, layer 5 is global)
        ('gemma3.attention.sliding_window_pattern', [True] * 5 + [False]),
        ('gemma3.rope.freq_base_swa', 10000.0),
    ]
    write_model(out, 'gemma3', h, t, embd_f16, extra_kv)


def gen_qwen35(out, embd_f16=False, variant='base'):
    # Hybrid gated delta net (linear attention) + full attention.
    # 4 layers, every 4th (layer 3) is full attention (interval pattern).
    # GDN: S = 16 (head_k_dim = head_v_dim), K = 2 groups, V = 4 heads
    #   key_dim = 32, value_dim = 64, conv_dim = 128, d_conv = 4
    # attention: 8 heads / 2 kv heads, head_dim 16 (rope)
    # variants (same seed/weights where the layout allows comparison):
    #   base     - separate qkv/gate + beta/alpha, recurrent_layers array
    #   fused    - fused attn_qkv_gate + ssm_beta_alpha (world1 tokens == base)
    #   interval - 8 layers, no recurrent_layers key, full_attention_interval=4
    #   tied     - no output.weight (output duplicated from token_embd)
    n_layer = 8 if variant == 'interval' else 4
    h = dict(n_layer=n_layer, n_embd=64, n_head=8, n_head_kv=2, head_dim=16, n_ff=128,
             d_state=16, n_group=2, dt_rank=4, d_conv=4, n_ff_gdn=128)
    E, HKV, D = h['n_embd'], h['n_head_kv'], h['head_dim']
    S, K, V, DC = h['d_state'], h['n_group'], h['dt_rank'], h['d_conv']
    key_dim, value_dim = S * K, S * V
    conv_dim = key_dim * 2 + value_dim
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1))]
    if variant != 'tied':
        t.append(('output.weight', rnd((258, E))))
    for i in range(h['n_layer']):
        recr = (i + 1) % 4 != 0  # layers 3 (and 7) are full attention
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.post_attention_norm.weight', rnd((E,), 0.1)),
        ]
        if recr:
            qkv   = rnd((conv_dim, E))
            gate  = rnd((value_dim, E))
            beta  = rnd((V, E))
            alpha = rnd((V, E))
            if variant == 'fused':
                t += [
                    (f'blk.{i}.attn_qkv_gate.weight', np.concatenate([qkv, gate], axis=0)),
                    (f'blk.{i}.ssm_conv1d.weight', rnd((conv_dim, DC))),  # ggml ne = {DC, conv_dim}
                    (f'blk.{i}.ssm_dt.bias', rnd((V,), 0.1)),
                    (f'blk.{i}.ssm_a', rnd((V,), 0.1) - 4.0),  # -exp(A_log), negative decay
                    (f'blk.{i}.ssm_beta_alpha.weight', np.concatenate([beta, alpha], axis=0)),
                    (f'blk.{i}.ssm_norm.weight', rnd((S,), 0.1)),
                    (f'blk.{i}.ssm_out.weight', rnd((E, value_dim))),
                ]
            else:
                t += [
                    (f'blk.{i}.attn_qkv.weight', qkv),
                    (f'blk.{i}.attn_gate.weight', gate),
                    (f'blk.{i}.ssm_conv1d.weight', rnd((conv_dim, DC))),  # ggml ne = {DC, conv_dim}
                    (f'blk.{i}.ssm_dt.bias', rnd((V,), 0.1)),
                    (f'blk.{i}.ssm_a', rnd((V,), 0.1) - 4.0),  # -exp(A_log), negative decay
                    (f'blk.{i}.ssm_beta.weight', beta),
                    (f'blk.{i}.ssm_alpha.weight', alpha),
                    (f'blk.{i}.ssm_norm.weight', rnd((S,), 0.1)),
                    (f'blk.{i}.ssm_out.weight', rnd((E, value_dim))),
                ]
        else:
            t += [
                (f'blk.{i}.attn_q.weight', rnd((h['n_head'] * D * 2, E))),  # fused Q + gate
                (f'blk.{i}.attn_k.weight', rnd((HKV * D, E))),
                (f'blk.{i}.attn_v.weight', rnd((HKV * D, E))),
                (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
                (f'blk.{i}.attn_q_norm.weight', rnd((D,), 0.1)),
                (f'blk.{i}.attn_k_norm.weight', rnd((D,), 0.1)),
            ]
        t += [
            (f'blk.{i}.ffn_gate.weight', rnd((h['n_ff'], E))),
            (f'blk.{i}.ffn_down.weight', rnd((E, h['n_ff']))),
            (f'blk.{i}.ffn_up.weight', rnd((h['n_ff'], E))),
        ]
    extra_kv = [
        ('qwen35.ssm.conv_kernel', DC),
        ('qwen35.ssm.inner_size', value_dim),  # upstream: ssm_d_inner = head_v_dim * n_v_heads
        ('qwen35.ssm.state_size', S),
        ('qwen35.ssm.time_step_rank', V),
        ('qwen35.ssm.group_count', K),
        ('qwen35.rope.dimension_sections', [3, 3, 2, 0]),  # required by upstream; equal text positions == neox
    ]
    if variant == 'interval':
        extra_kv.append(('qwen35.full_attention_interval', 4))
    elif variant == 'mtpflags':
        # upstream-style long flags array (trunk + one NextN/MTP layer flag):
        # the loader must truncate to n_layer and match the base weights
        extra_kv.append(('qwen35.attention.recurrent_layers', [1, 1, 1, 0, 0]))
    else:
        extra_kv.append(('qwen35.attention.recurrent_layers',
                         [1 if (i + 1) % 4 != 0 else 0 for i in range(n_layer)]))
    write_model(out, 'qwen35', h, t, embd_f16, extra_kv)


def gen_qwen35moe(out, embd_f16=False, variant='base'):
    # qwen35 hybrid (GDN + full attention) with a MoE FFN: 4 routed experts
    # (2 used) + 1 sigmoid-gated shared expert. Geometry matches the upstream
    # llama_model_qwen35moe loader.
    # variants (same weights where comparable):
    #   base / fused (attn_qkv_gate + ssm_beta_alpha) / interval (8 layers,
    #   full_attention_interval only) / tied (no output.weight)
    n_layer = 8 if variant == 'interval' else 4
    h = dict(n_layer=n_layer, n_embd=64, n_head=8, n_head_kv=2, head_dim=16, n_ff=64,
             d_state=16, n_group=2, dt_rank=4, d_conv=4,
             n_expert=4, n_expert_used=2, n_ff_exp=32, n_ff_shexp=64)
    E, HKV, D = h['n_embd'], h['n_head_kv'], h['head_dim']
    S, K, V, DC = h['d_state'], h['n_group'], h['dt_rank'], h['d_conv']
    key_dim, value_dim = S * K, S * V
    conv_dim = key_dim * 2 + value_dim
    t = [('token_embd.weight', rnd((258, E))),
         ('output_norm.weight', rnd((E,), 0.1))]
    if variant != 'tied':
        t.append(('output.weight', rnd((258, E))))
    for i in range(h['n_layer']):
        recr = (i + 1) % 4 != 0  # layers 3 (and 7) are full attention
        t += [
            (f'blk.{i}.attn_norm.weight', rnd((E,), 0.1)),
            (f'blk.{i}.post_attention_norm.weight', rnd((E,), 0.1)),
        ]
        if recr:
            qkv   = rnd((conv_dim, E))
            gate  = rnd((value_dim, E))
            beta  = rnd((V, E))
            alpha = rnd((V, E))
            if variant == 'fused':
                t += [
                    (f'blk.{i}.attn_qkv_gate.weight', np.concatenate([qkv, gate], axis=0)),
                    (f'blk.{i}.ssm_conv1d.weight', rnd((conv_dim, DC))),
                    (f'blk.{i}.ssm_dt.bias', rnd((V,), 0.1)),
                    (f'blk.{i}.ssm_a', rnd((V,), 0.1) - 4.0),
                    (f'blk.{i}.ssm_beta_alpha.weight', np.concatenate([beta, alpha], axis=0)),
                    (f'blk.{i}.ssm_norm.weight', rnd((S,), 0.1)),
                    (f'blk.{i}.ssm_out.weight', rnd((E, value_dim))),
                ]
            else:
                t += [
                    (f'blk.{i}.attn_qkv.weight', qkv),
                    (f'blk.{i}.attn_gate.weight', gate),
                    (f'blk.{i}.ssm_conv1d.weight', rnd((conv_dim, DC))),
                    (f'blk.{i}.ssm_dt.bias', rnd((V,), 0.1)),
                    (f'blk.{i}.ssm_a', rnd((V,), 0.1) - 4.0),
                    (f'blk.{i}.ssm_beta.weight', beta),
                    (f'blk.{i}.ssm_alpha.weight', alpha),
                    (f'blk.{i}.ssm_norm.weight', rnd((S,), 0.1)),
                    (f'blk.{i}.ssm_out.weight', rnd((E, value_dim))),
                ]
        else:
            t += [
                (f'blk.{i}.attn_q.weight', rnd((h['n_head'] * D * 2, E))),  # fused Q + gate
                (f'blk.{i}.attn_k.weight', rnd((HKV * D, E))),
                (f'blk.{i}.attn_v.weight', rnd((HKV * D, E))),
                (f'blk.{i}.attn_output.weight', rnd((E, h['n_head'] * D))),
                (f'blk.{i}.attn_q_norm.weight', rnd((D,), 0.1)),
                (f'blk.{i}.attn_k_norm.weight', rnd((D,), 0.1)),
            ]
        # MoE FFN (GGUF writer reverses dims)
        t += [
            (f'blk.{i}.ffn_gate_inp.weight', rnd((h['n_expert'], E))),
            (f'blk.{i}.ffn_gate_exps.weight', rnd((h['n_expert'], h['n_ff_exp'], E))),
            (f'blk.{i}.ffn_down_exps.weight', rnd((h['n_expert'], E, h['n_ff_exp']))),
            (f'blk.{i}.ffn_up_exps.weight', rnd((h['n_expert'], h['n_ff_exp'], E))),
            (f'blk.{i}.ffn_gate_inp_shexp.weight', rnd((E,))),
            (f'blk.{i}.ffn_gate_shexp.weight', rnd((h['n_ff_shexp'], E))),
            (f'blk.{i}.ffn_down_shexp.weight', rnd((E, h['n_ff_shexp']))),
            (f'blk.{i}.ffn_up_shexp.weight', rnd((h['n_ff_shexp'], E))),
        ]
    extra_kv = [
        ('qwen35moe.ssm.conv_kernel', DC),
        ('qwen35moe.ssm.inner_size', value_dim),
        ('qwen35moe.ssm.state_size', S),
        ('qwen35moe.ssm.time_step_rank', V),
        ('qwen35moe.ssm.group_count', K),
        ('qwen35moe.rope.dimension_sections', [3, 3, 2, 0]),  # required by upstream; equal text positions == neox
    ]
    if variant == 'interval':
        extra_kv.append(('qwen35moe.full_attention_interval', 4))
    else:
        extra_kv.append(('qwen35moe.attention.recurrent_layers',
                         [1 if (i + 1) % 4 != 0 else 0 for i in range(n_layer)]))
    write_model(out, 'qwen35moe', h, t, embd_f16, extra_kv)


def main():
    arch, out = sys.argv[1], sys.argv[2]
    embd_f16 = '--f16-embd' in sys.argv[3:]
    if arch == 'qwen3moe':
        gen_qwen3moe(out, embd_f16)
    elif arch == 'qwen3':
        gen_qwen3(out, embd_f16)
    elif arch == 'qwen2':
        gen_qwen2_common(out, 'qwen2', moe=False, embd_f16=embd_f16)
    elif arch == 'qwen2moe':
        gen_qwen2_common(out, 'qwen2moe', moe=True, embd_f16=embd_f16)
    elif arch == 'qwen':
        gen_qwen(out, embd_f16)
    elif arch == 'rwkv6qwen2':
        gen_rwkv6qwen2(out, embd_f16)
    elif arch == 'gemma3':
        gen_gemma3(out, embd_f16)
    elif arch == 'qwen35':
        gen_qwen35(out, embd_f16)
    elif arch == 'qwen35moe':
        gen_qwen35moe(out, embd_f16)
    elif arch.startswith('qwen35moe-'):
        # fixture variants: qwen35moe-fused / qwen35moe-interval / qwen35moe-tied
        gen_qwen35moe(out, embd_f16, arch[len('qwen35moe-'):])
    elif arch.startswith('qwen35-'):
        # fixture variants: qwen35-fused / qwen35-interval / qwen35-tied
        gen_qwen35(out, embd_f16, arch[len('qwen35-'):])
    else:
        raise SystemExit(f'unsupported arch: {arch}')


if __name__ == '__main__':
    main()

