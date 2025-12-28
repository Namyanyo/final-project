"""
Training script for NMT models
Supports both RNN and Transformer models
"""
import os
import argparse
import json
import time
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import numpy as np
from tqdm import tqdm

from models.rnn_nmt import create_rnn_model
from models.transformer_nmt import create_transformer_model
from utils.preprocess import DataPreprocessor


class TranslationDataset(Dataset):
    """Dataset for translation pairs"""

    def __init__(self, src_indices, tgt_indices):
        self.src_indices = src_indices
        self.tgt_indices = tgt_indices

    def __len__(self):
        return len(self.src_indices)

    def __getitem__(self, idx):
        return torch.tensor(self.src_indices[idx]), torch.tensor(self.tgt_indices[idx])


def collate_fn(batch):
    """Collate function for DataLoader with padding"""
    src_batch, tgt_batch = zip(*batch)

    src_batch = [torch.cat([torch.tensor([1]), s, torch.tensor([2])]) for s in src_batch]
    tgt_batch = [torch.cat([torch.tensor([1]), t, torch.tensor([2])]) for t in tgt_batch]

    src_lengths = torch.tensor([len(s) for s in src_batch])
    tgt_lengths = torch.tensor([len(t) for t in tgt_batch])

    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=0)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=0)

    return src_padded, tgt_padded, src_lengths, tgt_lengths


def create_masks(src, tgt, src_lengths=None):
    """Create masks for source and target sequences"""
    src_mask = (src != 0).long()

    tgt_mask = (tgt != 0).long()

    return src_mask, tgt_mask


def train_epoch(model, dataloader, optimizer, criterion, device, model_type='rnn',
                teacher_forcing_ratio=0.5, clip=1.0):
    """Train for one epoch"""
    model.train()
    epoch_loss = 0

    for batch_idx, (src, tgt, src_lengths, tgt_lengths) in enumerate(tqdm(dataloader, desc="Training")):
        src, tgt = src.to(device), tgt.to(device)
        src_lengths = src_lengths.to(device)

        optimizer.zero_grad()

        src_mask, tgt_mask = create_masks(src, tgt, src_lengths)

        if model_type == 'rnn':
            output = model(src, tgt, src_lengths, teacher_forcing_ratio)
        else:  
            output = model(src, tgt[:, :-1], src_mask, tgt_mask[:, :-1])

        output_dim = output.shape[-1]
        if model_type == 'rnn':
            output = output[:, 1:].contiguous().view(-1, output_dim)
            tgt = tgt[:, 1:].contiguous().view(-1)
        else:
            output = output.contiguous().view(-1, output_dim)
            tgt = tgt[:, 1:].contiguous().view(-1)

        loss = criterion(output, tgt)

 
        loss.backward()

   
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device, model_type='rnn'):
    """Evaluate model"""
    model.eval()
    epoch_loss = 0

    with torch.no_grad():
        for src, tgt, src_lengths, tgt_lengths in tqdm(dataloader, desc="Evaluating"):
            src, tgt = src.to(device), tgt.to(device)
            src_lengths = src_lengths.to(device)

            src_mask, tgt_mask = create_masks(src, tgt, src_lengths)

            if model_type == 'rnn':
                output = model(src, tgt, src_lengths, teacher_forcing_ratio=0)
            else:  
                output = model(src, tgt[:, :-1], src_mask, tgt_mask[:, :-1])
            output_dim = output.shape[-1]
            if model_type == 'rnn':
                output = output[:, 1:].contiguous().view(-1, output_dim)
                tgt = tgt[:, 1:].contiguous().view(-1)
            else:
                output = output.contiguous().view(-1, output_dim)
                tgt = tgt[:, 1:].contiguous().view(-1)

            loss = criterion(output, tgt)
            epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


def train_model(args):
    """Main training function"""

    if torch.cuda.is_available() and not args.no_cuda:
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() and not args.no_cuda:
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")

    preprocessor = DataPreprocessor(max_len=args.max_len, min_freq=args.min_freq)


    vocab_dir = os.path.join(args.data_dir, 'vocab')
    os.makedirs(vocab_dir, exist_ok=True)
    src_vocab_path = os.path.join(vocab_dir, 'src_vocab.pkl')
    tgt_vocab_path = os.path.join(vocab_dir, 'tgt_vocab.pkl')

    if os.path.exists(src_vocab_path) and os.path.exists(tgt_vocab_path) and not args.rebuild_vocab:
        print("Loading existing vocabularies...")
        preprocessor.load_vocab(src_vocab_path, tgt_vocab_path)
    else:
        print("Building vocabularies from training data...")
        train_data = preprocessor.load_data(os.path.join(args.data_dir, 'train.jsonl'))
        preprocessor.process_dataset(train_data, build_vocab=True)
        preprocessor.save_vocab(src_vocab_path, tgt_vocab_path)

    # Process datasets
    print("Processing datasets...")
    train_data = preprocessor.load_data(os.path.join(args.data_dir, 'train.jsonl'))
    train_pairs = preprocessor.process_dataset(train_data, build_vocab=False)

    val_data = preprocessor.load_data(os.path.join(args.data_dir, 'val.jsonl'))
    val_pairs = preprocessor.process_dataset(val_data, build_vocab=False)

    # Create datasets and dataloaders
    train_dataset = TranslationDataset(*zip(*train_pairs))
    val_dataset = TranslationDataset(*zip(*val_pairs))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate_fn)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Source vocabulary size: {len(preprocessor.src_vocab)}")
    print(f"Target vocabulary size: {len(preprocessor.tgt_vocab)}")

    # Create model
    if args.model_type == 'rnn':
        model = create_rnn_model(
            src_vocab_size=len(preprocessor.src_vocab),
            tgt_vocab_size=len(preprocessor.tgt_vocab),
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            rnn_type=args.rnn_type,
            attention_type=args.attention_type,
            dropout=args.dropout,
            device=device
        )
    else: 
        model = create_transformer_model(
            src_vocab_size=len(preprocessor.src_vocab),
            tgt_vocab_size=len(preprocessor.tgt_vocab),
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            max_len=args.max_len,
            dropout=args.dropout,
            pos_encoding=args.pos_encoding,
            norm_type=args.norm_type,
            device=device
        )

    print(f"\nModel architecture:\n{model}")
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=0) 
    optimizer = optim.Adam(model.parameters(), lr=args.lr)


    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                                      patience=2)


    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    checkpoint_dir = os.path.join(args.checkpoint_dir, args.exp_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    print(f"\nStarting training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        start_time = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device,
                                args.model_type, args.teacher_forcing_ratio, args.clip)
        val_loss = evaluate(model, val_loader, criterion, device, args.model_type)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        scheduler.step(val_loss)

        epoch_time = time.time() - start_time

        print(f'\nEpoch: {epoch + 1:02} | Time: {epoch_time:.2f}s')
        print(f'\tTrain Loss: {train_loss:.3f} | Train PPL: {np.exp(train_loss):.3f}')
        print(f'\t Val. Loss: {val_loss:.3f} |  Val. PPL: {np.exp(val_loss):.3f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'args': vars(args),
                'src_vocab_size': len(preprocessor.src_vocab),
                'tgt_vocab_size': len(preprocessor.tgt_vocab)
            }
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_model.pt'))
            print(f'\t=> Saved best model')

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'args': vars(args)
        }
        torch.save(checkpoint, os.path.join(checkpoint_dir, 'latest_model.pt'))

    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'args': vars(args)
    }
    with open(os.path.join(checkpoint_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f'\nTraining completed! Best validation loss: {best_val_loss:.3f}')


def main():
    parser = argparse.ArgumentParser(description='Train NMT model')


    parser.add_argument('--data_dir', type=str, default='data',
                        help='Directory containing train.jsonl, val.jsonl, test.jsonl')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--exp_name', type=str, required=True,
                        help='Experiment name for saving checkpoints')

    parser.add_argument('--model_type', type=str, choices=['rnn', 'transformer'], default='rnn',
                        help='Model type: rnn or transformer')

    parser.add_argument('--rnn_type', type=str, choices=['GRU', 'LSTM'], default='GRU',
                        help='RNN type for encoder and decoder')
    parser.add_argument('--attention_type', type=str, choices=['dot', 'multiplicative', 'additive'],
                        default='additive', help='Attention mechanism type')
    parser.add_argument('--hidden_dim', type=int, default=512,
                        help='Hidden dimension for RNN')
    parser.add_argument('--d_model', type=int, default=512,
                        help='Model dimension for Transformer')
    parser.add_argument('--num_heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--d_ff', type=int, default=2048,
                        help='Feed-forward dimension')
    parser.add_argument('--pos_encoding', type=str, choices=['absolute', 'relative'],
                        default='absolute', help='Positional encoding type')
    parser.add_argument('--norm_type', type=str, choices=['layer', 'rms'],
                        default='layer', help='Normalization type')
    parser.add_argument('--embed_dim', type=int, default=256,
                        help='Embedding dimension')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='Number of layers')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--clip', type=float, default=1.0,
                        help='Gradient clipping')
    parser.add_argument('--teacher_forcing_ratio', type=float, default=0.5,
                        help='Teacher forcing ratio (for RNN)')
    parser.add_argument('--max_len', type=int, default=100,
                        help='Maximum sequence length')
    parser.add_argument('--min_freq', type=int, default=2,
                        help='Minimum word frequency for vocabulary')
    parser.add_argument('--rebuild_vocab', action='store_true',
                        help='Rebuild vocabulary even if it exists')
    parser.add_argument('--no_cuda', action='store_true',
                        help='Disable CUDA')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()

    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    train_model(args)


if __name__ == '__main__':
    main()
