import re
import torch
import torch.nn as nn
from collections import Counter

PAD_IDX = 0
UNK_IDX = 1

def tokenize(text):
    return [w.lower() for w in re.findall(r'\b\w+\b', text)]

def build_vocab(texts, min_freq=1):
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    words = sorted([w for w, c in counter.items() if c >= min_freq])
    word_to_idx = {w: i + 2 for i, w in enumerate(words)}
    word_to_idx['<pad>'] = PAD_IDX
    word_to_idx['<unk>'] = UNK_IDX
    idx_to_word = {i: w for w, i in word_to_idx.items()}
    return word_to_idx, idx_to_word

def encode_text(text, word_to_idx, max_len=128):
    tokens = tokenize(text)[:max_len]
    return [word_to_idx.get(w, UNK_IDX) for w in tokens]

def convert_texts_to_ids(texts, word_to_idx, max_len=128, device=None):
    encoded = [encode_text(t, word_to_idx, max_len) for t in texts]
    pad_len = min(max_len, max(len(e) for e in encoded))
    padded = [e[:pad_len] + [PAD_IDX] * (pad_len - len(e)) for e in encoded]
    tensor = torch.tensor(padded, dtype=torch.long)
    if device is not None:
        tensor = tensor.to(device)
    return tensor

class TransformerEncoderModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, output_dim=64, max_len=128, dropout=0.1, num_heads=2, num_layers=2):
        super().__init__()
        self.embed_dim = embed_dim
        self.output_dim = output_dim
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation='relu',
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.proj = nn.Linear(embed_dim, output_dim)

    def forward(self, x):
        B, T = x.shape
        pad_mask = (x == PAD_IDX)
        emb = self.embed(x) + self.pos_embed[:, :T, :]
        out = self.encoder(emb, src_key_padding_mask=pad_mask)
        mask = (~pad_mask).float().unsqueeze(-1)
        if mask.sum() < 1e-8:
            pooled = out.mean(1)
        else:
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-8)
        return self.proj(pooled)
