import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, embedding_dim, eps = 1e-5):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x):
        rms = torch.sqrt((x**2).mean(dim = -1, keepdim = True) + self.eps)
        x_norm = (x / rms) * self.weight
        return x_norm

class RotaryEmbedding(nn.Module):
    def __init__(self, head_size, block_size, base = 10000):
        super().__init__()

        freq_indices = torch.arange(0, head_size, step = 2, dtype = torch.float32)
        inv_freq = 1 / base ** (freq_indices / head_size)
        positions = torch.arange(0, block_size, dtype = torch.float32)
        angles = torch.outer(positions, inv_freq)
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        self.register_buffer('cos', cos, persistent = False)
        self.register_buffer('sin', sin, persistent = False)

    def forward(self, x):
        B, H, T, D = x.shape
        cos = self.cos[:T].to(dtype = x.dtype)
        sin = self.sin[:T].to(dtype = x.dtype)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rotated_even = (x_even * cos) - (x_odd * sin)
        rotated_odd = (x_even * sin) + (x_odd * cos)
        out = torch.stack((rotated_even, rotated_odd), dim = -1).flatten(-2)
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, block_size, dropout, rope_base=10000):
        super().__init__()

        self.num_heads = num_heads
        if embedding_dim % num_heads != 0:
            raise ValueError
        
        self.head_size = embedding_dim // num_heads
        
        if self.head_size % 2 != 0:
            raise ValueError
        else:
            self.q_proj = nn.Linear(embedding_dim, embedding_dim, bias = False)
            self.k_proj = nn.Linear(embedding_dim, embedding_dim, bias = False)
            self.v_proj = nn.Linear(embedding_dim, embedding_dim, bias = False)
            self.out_proj = nn.Linear(embedding_dim, embedding_dim, bias = False)
            self.rope = RotaryEmbedding(
                head_size = self.head_size,
                block_size = block_size,
                base = rope_base
            )
            self.attn_dropout = dropout
            self.out_dropout = nn.Dropout(self.attn_dropout)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.reshape(B, T, self.num_heads, self.head_size)
        k = k.reshape(B, T, self.num_heads, self.head_size)
        v = v.reshape(B, T, self.num_heads, self.head_size)

        q = q.transpose(2, 1)
        k = k.transpose(2, 1)
        v = v.transpose(2, 1)

        q = self.rope(q)
        k = self.rope(k)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p = self.attn_dropout if self.training else 0.0,
            is_causal = True
            )
        out = out.transpose(2, 1)
        out = out.reshape(B, T, C)
        out = self.out_proj(out)
        out = self.out_dropout(out)
        return out

class SwiGLU(nn.Module):
    def __init__(self, embedding_dim, dropout):
        super().__init__()

        hidden_dim = int(8 * embedding_dim / 3)
        self.gate_proj = nn.Linear(embedding_dim, hidden_dim, bias = False)
        self.up_proj = nn.Linear(embedding_dim, hidden_dim, bias = False)
        self.down_proj = nn.Linear(hidden_dim, embedding_dim, bias = False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        hidden = F.silu(gate) * up
        hidden = self.down_proj(hidden)
        out = self.dropout(hidden)
        return out

class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, block_size,
                 dropout, rope_base = 10000, rms_norm_eps = 1e-5):
        super().__init__()

        self.norm1 = RMSNorm(
            embedding_dim,
            rms_norm_eps
        )
        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads,
            block_size,
            dropout,
            rope_base
        )
        self.norm2 = RMSNorm(
            embedding_dim,
            rms_norm_eps
        )
        self.ffn = SwiGLU(
            embedding_dim,
            dropout
        )
    def forward(self, x):
        norm_x = self.norm1(x)
        attn_out = self.attention(norm_x)
        x = x + attn_out
        norm_x2 = self.norm2(x)
        ffn_out = self.ffn(norm_x2)
        x = x + ffn_out
        return x

class ChessGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        vocab_size = config["tokenizer"]["vocab_size"]        
        model_cfg = config["model"]
        embedding_dim = model_cfg["embedding_dim"]           
        block_size = model_cfg["block_size"]                 
        num_heads = model_cfg["num_heads"]                 
        num_layers = model_cfg["num_layers"]                
        dropout = model_cfg["dropout"]                       
        rope_base = model_cfg["rope_base"]                    
        rms_norm_eps = model_cfg["rms_norm_eps"]              
        weight_tying = model_cfg["weight_tying"]   

        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim,
                num_heads,
                block_size,
                dropout,
                rope_base = rope_base,
                rms_norm_eps = rms_norm_eps
            )
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(
            embedding_dim,
            rms_norm_eps
        )

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean = 0.0, std = 0.02)
                
        self.lm_head = nn.Linear(embedding_dim, vocab_size, bias = False)
        if weight_tying:
            self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids):
        B, T = input_ids.shape
        if T > self.block_size:
            raise ValueError
        x = self.dropout(self.token_embedding(input_ids))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm(x))
        return logits
