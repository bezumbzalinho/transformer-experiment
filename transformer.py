import torch
from torch import nn
import torch.nn.functional as F
import math

class FeedForward(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class AttentionBlock(nn.Module):
    def __init__(self, d_model, dk, dv):
        super().__init__()

        self.dk = dk

        self.wq = nn.Linear(d_model, dk, bias=False)
        self.wk = nn.Linear(d_model, dk, bias=False)
        self.wv = nn.Linear(d_model, dv, bias=False)


    def forward(self, x: torch.Tensor, mask: torch.tensor=None, decoder_mask:bool=False) -> torch.Tensor:
        # x: (B, n, D)
        Q = self.wq(x)          # (B, n, dk)
        K = self.wk(x)          # (B, n, dk)
        V = self.wv(x)          # (B, n, dv)

        #H = (Q @ K.T) / math.sqrt(self.dk)
        H = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.dk)
        #  (B, n, n)

        if mask is not None:
            col_mask = (mask == 0)              # (B, n)
            col_mask = col_mask.unsqueeze(1)    # (B, 1, n)
            H = H.masked_fill(col_mask, float("-inf"))

        if decoder_mask:
            n = H.size(1)
            m = torch.triu(torch.ones(n, n, dtype=torch.bool, device=H.device), diagonal=1)
            H = H.masked_fill(m, float('-inf'))

        A = F.softmax(H, dim=-1)        # (B, n, n)

        return A @ V                    # (B, n, dv)
    
class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, d_model, h, dv, dk):
        super().__init__()

        self.h = h
        self.wo = nn.Linear(dv*h, d_model, bias=False)

        self.heads = nn.ModuleList([
            AttentionBlock(d_model=d_model, dk=dk, dv=dv) for _ in range(h)
        ])

    def forward(self, x, mask: torch.tensor=None, decoder_mask:bool = False) -> torch.Tensor:
        # x: (B, n, D)
        heads_out = [head(x, mask, decoder_mask) for head in self.heads]  # (h, B, n, dv)
        concat = torch.cat(heads_out, dim=-1)               # (B, n, dv*h=D)
        return self.wo(concat)                              # (B, n, D)


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, dk, dv):
        super().__init__()

        self.dk = dk

        self.wq = nn.Linear(d_model, dk, bias=False)
        self.wk = nn.Linear(d_model, dk, bias=False)
        self.wv = nn.Linear(d_model, dv, bias=False)


    def forward(self, input: torch.Tensor, output: torch.Tensor, mask: torch.tensor=None) -> torch.Tensor:
        # input:  (B, src_len, D)
        # output: (B, tgt_len, D)

        Q = self.wq(output)         # (B, tgt_len, dk)
        K = self.wk(input)          # (B, src_len, dk)
        V = self.wv(input)          # (B, src_len, dv)

        #H = (Q @ K.T) / math.sqrt(self.dk)
        H = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.dk)   # (B, tgt_len, src_len)

        if mask is not None:
            col_mask = (mask == 0)              # (B, src_len)
            col_mask = col_mask.unsqueeze(1)    # (B, 1, src_len)
            H = H.masked_fill(col_mask, float("-inf"))

        A = F.softmax(H, dim=-1)        # (B, tgt_len, src_len)

        return A @ V                    # (B, tgt_len, dv)
    

class MultiHeadCrossAttentionBlock(nn.Module):
    def __init__(self, d_model, h, dv, dk):
        super().__init__()

        self.h = h
        self.wo = nn.Linear(dv*h, d_model, bias=False)

        self.heads = nn.ModuleList([
            CrossAttentionBlock(d_model=d_model, dk=dk, dv=dv) for _ in range(h)
        ])

    def forward(self, input, output, mask: torch.tensor=None) -> torch.Tensor:
        # input:  (B, n, D)
        # output: (B, n, D)
        heads_out = [head(input, output, mask) for head in self.heads]    # (h, B, n, dv)
        return self.wo(torch.cat(heads_out, dim=-1))                # (B, n, D)
    

class TransformerEncoder(nn.Module):
    def __init__(self, d_model, h, dv, dk, mlp_hidden_dim, p):
        super().__init__()

        self.attention = MultiHeadAttentionBlock(d_model=d_model, h=h, dv=dv, dk=dk)
        self.mlp = FeedForward(d_model=d_model, hidden_dim=mlp_hidden_dim)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=p)


    def forward(self, x, mask) -> torch.Tensor:
        # x: (B, n, D)
        attention_out = self.attention(x, mask)         # (B, n, D)
        attention_out = self.dropout(attention_out)     # (B, n, D)
        z = self.ln1(x + attention_out)                 # (B, n, D)

        mlp_out = self.mlp(z)                   # (B, n, D)
        mlp_out = self.dropout(mlp_out)         # (B, n, D)
        return self.ln2(z + mlp_out)            # (B, n, D)
    

class TransformerDecoder(nn.Module):
    def __init__(self, d_model, h, dv, dk, mlp_hidden_dim, p):
        super().__init__()

        self.masked_attention = MultiHeadAttentionBlock(d_model=d_model, h=h, dv=dv, dk=dk)
        self.cross_attention = MultiHeadCrossAttentionBlock(d_model=d_model, h=h, dv=dv, dk=dk)
        self.mlp = FeedForward(d_model=d_model, hidden_dim=mlp_hidden_dim)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=p)

    def forward(self, input, output, encoder_mask, decoder_mask) -> torch.Tensor:
        # input:  (B, n, D)
        # output: (B, n, D)
        masked_attention_out = self.masked_attention(output, decoder_mask, decoder_mask=True)   # (B, n, D)
        masked_attention_out = self.dropout(masked_attention_out)                               # (B, n, D)
        z_out = self.ln1(output + masked_attention_out)                                         # (B, n, D)

        cross_attention_out = self.cross_attention(input, z_out, encoder_mask)                  # (B, n, D)
        cross_attention_out = self.dropout(cross_attention_out)                                 # (B, n, D)
        z_out = self.ln2(z_out + cross_attention_out)                                           # (B, n, D)

        mlp_out = self.mlp(z_out)                                                               # (B, n, D)
        mlp_out = self.dropout(mlp_out)                                                         # (B, n, D)
        return self.ln3(z_out + mlp_out)                                                        # (B, n, D)
    

def positional_encoding(n, d, device=torch.device('cpu'), dtype=torch.float32):
    i = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)
    j = torch.arange(d, device=device, dtype=dtype).unsqueeze(0)

    denom = torch.pow(10000, (2 * (j // 2)) / d)

    pe = torch.zeros(n, d, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(i / denom[:, 0::2])
    pe[:, 1::2] = torch.cos(i / denom[:, 1::2])

    return pe

class Transformer(nn.Module):
    def __init__(self, d_model, h, dv, dk, mlp_hidden_dim, encoder_nr, decoder_nr, vocab_size, p):
        super().__init__()

        self.encoders = nn.ModuleList([ # d_model, h, dv, dk, mlp_hidden_dim
            TransformerEncoder(d_model=d_model, h=h, dv=dv, dk=dk, mlp_hidden_dim=mlp_hidden_dim, p=p) for _ in range(encoder_nr)
        ])

        self.decoders = nn.ModuleList([ # d_model, h, dv, dk, mlp_hidden_dim
            TransformerDecoder(d_model=d_model, h=h, dv=dv, dk=dk, mlp_hidden_dim=mlp_hidden_dim, p=p) for _ in range(decoder_nr)
        ])

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.linear = nn.Linear(d_model, vocab_size, bias=False)
        self.dropout = nn.Dropout(p=p)


    def forward(self, input, output, input_mask, output_mask) -> torch.Tensor:

        # input:  (B, src_len)
        # output: (B, tgt_len)

        # input_mask:  (B, src_len)
        # output_mask: (B, tgt_len)

        y = self.embedding(input)       # (B, src_len, D)
        z = self.embedding(output)      # (B, tgt_len, D)

        PE_in  = positional_encoding(y.size(1), y.size(2), device=y.device, dtype=y.dtype)
        PE_out = positional_encoding(z.size(1), z.size(2), device=z.device, dtype=z.dtype)

        y = y+PE_in                     # (B, src_len, D)
        z = z+PE_out                    # (B, tgt_len, D)

        y = self.dropout(y)             # (B, src_len, D)
        z = self.dropout(z)             # (B, tgt_len, D)

        for enc in self.encoders:
            y = enc(y, input_mask)                      # (B, src_len, D)

        for dec in self.decoders:
            z = dec(y, z, input_mask, output_mask)      # (B, tgt_len, D)

        return self.linear(z)           # (B, tgt_len, vocab_size)