"""
Transformer-based Neural Machine Translation
Implements encoder-decoder Transformer with different position encodings and normalizations
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AbsolutePositionalEncoding(nn.Module):
    """Absolute sinusoidal positional encoding"""

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(AbsolutePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  

        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :].to(x.device)
        return self.dropout(x)


class RelativePositionalEncoding(nn.Module):
    """Relative positional encoding (simplified version)"""

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(RelativePositionalEncoding, self).__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)
        self.max_len = max_len

  
        self.rel_pos_emb = nn.Embedding(2 * max_len - 1, d_model)

    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, _ = x.size()

        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.rel_pos_emb(positions)

        x = x + pos_emb
        return self.dropout(x)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""

    def __init__(self, d_model, eps=1e-6):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):

        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        x_norm = x / rms
        return self.weight * x_norm


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism"""

    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: [batch_size, seq_len, d_model]
            key: [batch_size, seq_len, d_model]
            value: [batch_size, seq_len, d_model]
            mask: [batch_size, 1, 1, seq_len] or [batch_size, 1, seq_len, seq_len]
        """
        batch_size = query.size(0)
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:

            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context = torch.matmul(attn_weights, V)

        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(context)

        return output, attn_weights


class PositionwiseFeedForward(nn.Module):
    """Position-wise feed-forward network"""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


class TransformerEncoderLayer(nn.Module):
    """Single Transformer encoder layer"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, norm_type='layer'):
        super(TransformerEncoderLayer, self).__init__()

        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)

        # Choose normalization type
        if norm_type == 'layer':
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
        elif norm_type == 'rms':
            self.norm1 = RMSNorm(d_model)
            self.norm2 = RMSNorm(d_model)
        else:
            raise ValueError(f"Unsupported normalization type: {norm_type}")

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):

        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))

        return x


class TransformerDecoderLayer(nn.Module):
    """Single Transformer decoder layer"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, norm_type='layer'):
        super(TransformerDecoderLayer, self).__init__()

        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)

        # Choose normalization type
        if norm_type == 'layer':
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.norm3 = nn.LayerNorm(d_model)
        elif norm_type == 'rms':
            self.norm1 = RMSNorm(d_model)
            self.norm2 = RMSNorm(d_model)
            self.norm3 = RMSNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        # Self-attention
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(attn_output))

        # Cross-attention
        attn_output, cross_attn_weights = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout2(attn_output))

        # Feed-forward
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))

        return x, cross_attn_weights


class TransformerEncoder(nn.Module):
    """Transformer Encoder"""

    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers,
                 max_len=5000, dropout=0.1, pos_encoding='absolute', norm_type='layer'):
        super(TransformerEncoder, self).__init__()

        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)

        if pos_encoding == 'absolute':
            self.pos_encoding = AbsolutePositionalEncoding(d_model, max_len, dropout)
        elif pos_encoding == 'relative':
            self.pos_encoding = RelativePositionalEncoding(d_model, max_len, dropout)
        else:
            raise ValueError(f"Unsupported positional encoding: {pos_encoding}")

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout, norm_type)
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_mask=None):
        """
        Args:
            src: [batch_size, src_len]
            src_mask: [batch_size, src_len]
        """

        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)


        if src_mask is not None:
            src_mask = src_mask.unsqueeze(1).unsqueeze(2)  

        for layer in self.layers:
            x = layer(x, src_mask)

        return x


class TransformerDecoder(nn.Module):
    """Transformer Decoder"""

    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers,
                 max_len=5000, dropout=0.1, pos_encoding='absolute', norm_type='layer'):
        super(TransformerDecoder, self).__init__()

        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)

        if pos_encoding == 'absolute':
            self.pos_encoding = AbsolutePositionalEncoding(d_model, max_len, dropout)
        elif pos_encoding == 'relative':
            self.pos_encoding = RelativePositionalEncoding(d_model, max_len, dropout)

        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, num_heads, d_ff, dropout, norm_type)
            for _ in range(num_layers)
        ])

        self.fc = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        """
        Args:
            tgt: [batch_size, tgt_len]
            encoder_output: [batch_size, src_len, d_model]
            src_mask: [batch_size, src_len]
            tgt_mask: [batch_size, tgt_len]
        """

        x = self.embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)


        batch_size, tgt_len = tgt.size()
        causal_mask = torch.tril(torch.ones(tgt_len, tgt_len)).to(tgt.device)
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  

        if tgt_mask is not None:
            tgt_mask = tgt_mask.unsqueeze(1).unsqueeze(2)  
            causal_mask = causal_mask * tgt_mask

        if src_mask is not None:
            src_mask = src_mask.unsqueeze(1).unsqueeze(2)
        for layer in self.layers:
            x, _ = layer(x, encoder_output, src_mask, causal_mask)

        output = self.fc(x)

        return output


class Transformer(nn.Module):
    """Complete Transformer model for machine translation"""

    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8,
                 d_ff=2048, num_layers=6, max_len=5000, dropout=0.1,
                 pos_encoding='absolute', norm_type='layer', device='cpu'):
        super(Transformer, self).__init__()

        self.encoder = TransformerEncoder(
            src_vocab_size, d_model, num_heads, d_ff, num_layers,
            max_len, dropout, pos_encoding, norm_type
        )

        self.decoder = TransformerDecoder(
            tgt_vocab_size, d_model, num_heads, d_ff, num_layers,
            max_len, dropout, pos_encoding, norm_type
        )

        self.device = device
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        Args:
            src: [batch_size, src_len]
            tgt: [batch_size, tgt_len]
            src_mask: [batch_size, src_len]
            tgt_mask: [batch_size, tgt_len]
        """
        encoder_output = self.encoder(src, src_mask)
        output = self.decoder(tgt, encoder_output, src_mask, tgt_mask)

        return output

    def translate(self, src, src_mask=None, max_len=100, beam_size=1):
        """
        Translate source sentence(s)
        Args:
            src: [batch_size, src_len]
            src_mask: [batch_size, src_len]
            max_len: maximum translation length
            beam_size: beam size for beam search
        """
        self.eval()
        with torch.no_grad():
            if beam_size == 1:
                return self._greedy_decode(src, src_mask, max_len)
            else:
                return self._beam_search_decode(src, src_mask, max_len, beam_size)

    def _greedy_decode(self, src, src_mask, max_len):
        """Greedy decoding"""
        batch_size = src.size(0)

        encoder_output = self.encoder(src, src_mask)

        tgt = torch.ones(batch_size, 1).long().to(self.device)  

        for _ in range(max_len):
            output = self.decoder(tgt, encoder_output, src_mask, None)

            next_token = output[:, -1, :].argmax(dim=-1).unsqueeze(1)
            tgt = torch.cat([tgt, next_token], dim=1)
            if (next_token == 2).all(): 
                break

        return tgt

    def _beam_search_decode(self, src, src_mask, max_len, beam_size):
        """Beam search decoding (simplified for single sentence)"""
        batch_size = src.size(0)
        if batch_size > 1:
            return self._greedy_decode(src, src_mask, max_len)
        encoder_output = self.encoder(src, src_mask)
        beams = [(torch.ones(1, 1).long().to(self.device), 0.0)]

        for _ in range(max_len):
            candidates = []

            for seq, score in beams:
                if seq[0, -1].item() == 2: 
                    candidates.append((seq, score))
                    continue

                output = self.decoder(seq, encoder_output, src_mask, None)
                log_probs = F.log_softmax(output[:, -1, :], dim=-1)

                top_log_probs, top_indices = log_probs.topk(beam_size)

                for i in range(beam_size):
                    new_seq = torch.cat([seq, top_indices[:, i].unsqueeze(1)], dim=1)
                    new_score = score + top_log_probs[0, i].item()
                    candidates.append((new_seq, new_score))
            beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_size]

            if all(seq[0, -1].item() == 2 for seq, _ in beams):
                break

        return beams[0][0]


def create_transformer_model(src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8,
                             d_ff=2048, num_layers=6, max_len=5000, dropout=0.1,
                             pos_encoding='absolute', norm_type='layer', device='cpu'):
    """Create a Transformer model with specified configuration"""
    model = Transformer(
        src_vocab_size, tgt_vocab_size, d_model, num_heads, d_ff,
        num_layers, max_len, dropout, pos_encoding, norm_type, device
    )

    return model.to(device)
