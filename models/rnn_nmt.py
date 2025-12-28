"""
RNN-based Neural Machine Translation Models
Implements Encoder-Decoder with different attention mechanisms
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """RNN Encoder with GRU/LSTM"""

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2, rnn_type='GRU', dropout=0.3):
        super(Encoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        if rnn_type == 'GRU':
            self.rnn = nn.GRU(embed_dim, hidden_dim, num_layers,
                              batch_first=True, dropout=dropout if num_layers > 1 else 0)
        elif rnn_type == 'LSTM':
            self.rnn = nn.LSTM(embed_dim, hidden_dim, num_layers,
                               batch_first=True, dropout=dropout if num_layers > 1 else 0)
        else:
            raise ValueError(f"Unsupported RNN type: {rnn_type}")

    def forward(self, src, src_lengths=None):
        """
        Args:
            src: [batch_size, seq_len]
            src_lengths: [batch_size] - actual lengths of source sequences
        Returns:
            outputs: [batch_size, seq_len, hidden_dim]
            hidden: hidden state
        """
        embedded = self.dropout(self.embedding(src))  

        if src_lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, src_lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            outputs, hidden = self.rnn(packed)
            outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
        else:
            outputs, hidden = self.rnn(embedded)

        return outputs, hidden


class DotProductAttention(nn.Module):
    """Dot-product attention mechanism"""

    def __init__(self, hidden_dim):
        super(DotProductAttention, self).__init__()
        self.hidden_dim = hidden_dim

    def forward(self, query, keys, values, mask=None):
        """
        Args:
            query: [batch_size, hidden_dim] - decoder hidden state
            keys: [batch_size, seq_len, hidden_dim] - encoder outputs
            values: [batch_size, seq_len, hidden_dim] - encoder outputs
            mask: [batch_size, seq_len] - mask for padded positions
        Returns:
            context: [batch_size, hidden_dim]
            attn_weights: [batch_size, seq_len]
        """
        # Calculate attention scores
        scores = torch.bmm(keys, query.unsqueeze(2)).squeeze(2)  
        scores = scores / (self.hidden_dim ** 0.5)  

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)  
        context = torch.bmm(attn_weights.unsqueeze(1), values).squeeze(1)  

        return context, attn_weights


class MultiplicativeAttention(nn.Module):
    """Multiplicative (Luong) attention mechanism"""

    def __init__(self, hidden_dim):
        super(MultiplicativeAttention, self).__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, query, keys, values, mask=None):
        """
        Args:
            query: [batch_size, hidden_dim]
            keys: [batch_size, seq_len, hidden_dim]
            values: [batch_size, seq_len, hidden_dim]
            mask: [batch_size, seq_len]
        """
      
        query_transformed = self.W(query)  

        # Calculate attention scores
        scores = torch.bmm(keys, query_transformed.unsqueeze(2)).squeeze(2) 

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), values).squeeze(1)

        return context, attn_weights


class AdditiveAttention(nn.Module):
    """Additive (Bahdanau) attention mechanism"""

    def __init__(self, hidden_dim):
        super(AdditiveAttention, self).__init__()
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1)

    def forward(self, query, keys, values, mask=None):
        """
        Args:
            query: [batch_size, hidden_dim]
            keys: [batch_size, seq_len, hidden_dim]
            values: [batch_size, seq_len, hidden_dim]
            mask: [batch_size, seq_len]
        """
        batch_size, seq_len, _ = keys.size()

      
        query_transformed = self.W_q(query).unsqueeze(1)  
        keys_transformed = self.W_k(keys)  

        # Calculate attention scores
        scores = self.v(torch.tanh(query_transformed + keys_transformed)) 
        scores = scores.squeeze(2)  

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), values).squeeze(1)

        return context, attn_weights


class Decoder(nn.Module):
    """RNN Decoder with attention"""

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2,
                 rnn_type='GRU', attention_type='additive', dropout=0.3):
        super(Decoder, self).__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        if attention_type == 'dot':
            self.attention = DotProductAttention(hidden_dim)
        elif attention_type == 'multiplicative':
            self.attention = MultiplicativeAttention(hidden_dim)
        elif attention_type == 'additive':
            self.attention = AdditiveAttention(hidden_dim)
        else:
            raise ValueError(f"Unsupported attention type: {attention_type}")

        # RNN input: embedding + context
        if rnn_type == 'GRU':
            self.rnn = nn.GRU(embed_dim + hidden_dim, hidden_dim, num_layers,
                              batch_first=True, dropout=dropout if num_layers > 1 else 0)
        elif rnn_type == 'LSTM':
            self.rnn = nn.LSTM(embed_dim + hidden_dim, hidden_dim, num_layers,
                               batch_first=True, dropout=dropout if num_layers > 1 else 0)

        # Output projection
        self.fc = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, tgt, hidden, encoder_outputs, mask=None):
        """
        Args:
            tgt: [batch_size, 1] - current target token
            hidden: previous hidden state
            encoder_outputs: [batch_size, src_len, hidden_dim]
            mask: [batch_size, src_len]
        Returns:
            output: [batch_size, vocab_size]
            hidden: new hidden state
            attn_weights: [batch_size, src_len]
        """
        embedded = self.dropout(self.embedding(tgt))  

     
        if self.rnn_type == 'GRU':
            query = hidden[-1]  
        else: 
            query = hidden[0][-1]

        # Calculate attention
        context, attn_weights = self.attention(query, encoder_outputs, encoder_outputs, mask)

        # Concatenate embedding and context
        rnn_input = torch.cat([embedded, context.unsqueeze(1)], dim=2)  

        # RNN forward
        rnn_output, hidden = self.rnn(rnn_input, hidden) 

        # Output projection
        output = self.fc(torch.cat([rnn_output.squeeze(1), context], dim=1))  

        return output, hidden, attn_weights


class Seq2Seq(nn.Module):
    """Complete Seq2Seq model with encoder and decoder"""

    def __init__(self, encoder, decoder, device):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt, src_lengths=None, teacher_forcing_ratio=0.5):
        """
        Args:
            src: [batch_size, src_len]
            tgt: [batch_size, tgt_len]
            src_lengths: [batch_size]
            teacher_forcing_ratio: probability of using teacher forcing
        Returns:
            outputs: [batch_size, tgt_len, vocab_size]
        """
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.vocab_size

        # Tensor to store decoder outputs
        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(self.device)

        # Encode
        encoder_outputs, hidden = self.encoder(src, src_lengths)

        # Create mask for attention (1 for valid positions, 0 for padding)
        if src_lengths is not None:
            mask = torch.zeros(batch_size, src.size(1)).to(self.device)
            for i, length in enumerate(src_lengths):
                mask[i, :length] = 1
        else:
            mask = None

 
        decoder_input = tgt[:, 0].unsqueeze(1) 

    
        for t in range(1, tgt_len):
            output, hidden, _ = self.decoder(decoder_input, hidden, encoder_outputs, mask)
            outputs[:, t] = output

    
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = output.argmax(1).unsqueeze(1)
            decoder_input = tgt[:, t].unsqueeze(1) if teacher_force else top1

        return outputs

    def translate(self, src, src_lengths=None, max_len=100, beam_size=1):
        """
        Translate source sentence(s)
        Args:
            src: [batch_size, src_len]
            src_lengths: [batch_size]
            max_len: maximum translation length
            beam_size: beam size for beam search (1 for greedy)
        Returns:
            translations: [batch_size, max_len]
        """
        self.eval()
        with torch.no_grad():
            if beam_size == 1:
                return self._greedy_decode(src, src_lengths, max_len)
            else:
                return self._beam_search_decode(src, src_lengths, max_len, beam_size)

    def _greedy_decode(self, src, src_lengths, max_len):
        """Greedy decoding"""
        batch_size = src.size(0)

        encoder_outputs, hidden = self.encoder(src, src_lengths)

        if src_lengths is not None:
            mask = torch.zeros(batch_size, src.size(1)).to(self.device)
            for i, length in enumerate(src_lengths):
                mask[i, :length] = 1
        else:
            mask = None

  
        decoder_input = torch.ones(batch_size, 1).long().to(self.device)  # <sos> = 1
        translations = [decoder_input]

        for _ in range(max_len):
            output, hidden, _ = self.decoder(decoder_input, hidden, encoder_outputs, mask)
            top1 = output.argmax(1).unsqueeze(1)
            translations.append(top1)
            decoder_input = top1
 
            if (top1 == 2).all(): 
                break

        return torch.cat(translations, dim=1)

    def _beam_search_decode(self, src, src_lengths, max_len, beam_size):
        """Beam search decoding"""
 
        batch_size = src.size(0)
        if batch_size > 1:
      
            return self._greedy_decode(src, src_lengths, max_len)

        encoder_outputs, hidden = self.encoder(src, src_lengths)

        if src_lengths is not None:
            mask = torch.zeros(1, src.size(1)).to(self.device)
            mask[0, :src_lengths[0]] = 1
        else:
            mask = None

        beams = [(torch.ones(1, 1).long().to(self.device), 0.0, hidden)]

        for _ in range(max_len):
            candidates = []

            for seq, score, h in beams:
                if seq[0, -1].item() == 2: 
                    candidates.append((seq, score, h))
                    continue

                decoder_input = seq[:, -1].unsqueeze(1)
                output, new_hidden, _ = self.decoder(decoder_input, h, encoder_outputs, mask)

                log_probs = F.log_softmax(output, dim=-1)
                top_log_probs, top_indices = log_probs.topk(beam_size)

                for i in range(beam_size):
                    new_seq = torch.cat([seq, top_indices[:, i].unsqueeze(1)], dim=1)
                    new_score = score + top_log_probs[0, i].item()
                    candidates.append((new_seq, new_score, new_hidden))
            beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_size]
            if all(seq[0, -1].item() == 2 for seq, _, _ in beams):
                break
        best_seq = beams[0][0]
        return best_seq


def create_rnn_model(src_vocab_size, tgt_vocab_size, embed_dim=256, hidden_dim=512,
                     num_layers=2, rnn_type='GRU', attention_type='additive',
                     dropout=0.3, device='cpu'):
    """
    Create a complete RNN-based Seq2Seq model
    """
    encoder = Encoder(src_vocab_size, embed_dim, hidden_dim, num_layers, rnn_type, dropout)
    decoder = Decoder(tgt_vocab_size, embed_dim, hidden_dim, num_layers, rnn_type, attention_type, dropout)
    model = Seq2Seq(encoder, decoder, device).to(device)

    return model
