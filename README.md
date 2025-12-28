# Chinese-English Neural Machine Translation

This project implements and compares RNN-based and Transformer-based Neural Machine Translation (NMT) models for Chinese-English translation.

## Project Structure

```
project/
├── data/                      # Dataset directory
│   ├── train.jsonl            # Training data
│   ├── val.jsonl              # Validation data
│   ├── test.jsonl             # Test data
│   └── vocab/                 # Vocabulary files (auto-generated)
│       ├── src_vocab.pkl
│       └── tgt_vocab.pkl
├── models/                     # Model implementations
│   ├── rnn_nmt.py              # RNN-based Seq2Seq models
│   └── transformer_nmt.py      # Transformer models
├── utils/                      # Utility modules
│   └── preprocess.py           # Data preprocessing
├── configs/                    # Configuration files
├── train.py                    # Training script
├── infer.py                    # Inference script (one-click translation)
├── evaluate.py                 # Evaluation script
└── README.md                   # This file
```

## Features

### RNN-based NMT
- **Architecture**: Encoder-Decoder with 2-layer unidirectional GRU/LSTM
- **Attention Mechanisms**:
  - Dot-product attention
  - Multiplicative (Luong) attention
  - Additive (Bahdanau) attention
- **Training Strategies**:
  - Teacher forcing
  - Free running
- **Decoding Strategies**:
  - Greedy decoding
  - Beam search

### Transformer-based NMT
- **Architecture**: Encoder-Decoder Transformer (built from scratch)
- **Positional Encoding**:
  - Absolute sinusoidal encoding
  - Relative positional encoding
- **Normalization**:
  - LayerNorm
  - RMSNorm
- **Hyperparameter Studies**: Batch size, learning rate, model scale

## Installation

### Requirements
```bash
pip install torch
pip install jieba
pip install nltk
```

### Setup
1. Clone this repository
2. Install dependencies
3. Prepare your data in JSONL format with `chinese` and `english` fields

## Usage

### 1. Data Preprocessing

Data will be automatically preprocessed during training. The preprocessing includes:
- Chinese tokenization (Jieba)
- English tokenization (NLTK)
- Vocabulary construction
- Sequence encoding

### 2. Training

#### Train RNN-based model with Bahdanau attention:
```bash
python train.py \
  --model_type rnn \
  --rnn_type GRU \
  --attention_type additive \
  --exp_name rnn_gru_bahdanau \
  --data_dir data \
  --batch_size 32 \
  --epochs 20 \
  --lr 0.001
```

#### Train RNN with different attention mechanisms:
```bash
# Dot-product attention
python train.py --model_type rnn --attention_type dot --exp_name rnn_dot

# Multiplicative attention
python train.py --model_type rnn --attention_type multiplicative --exp_name rnn_mult
```

#### Train Transformer model:
```bash
python train.py \
  --model_type transformer \
  --d_model 512 \
  --num_heads 8 \
  --num_layers 6 \
  --exp_name transformer_base \
  --data_dir data \
  --batch_size 32 \
  --epochs 20 \
  --lr 0.0001
```


### 3. Inference (One-Click Translation)

#### Interactive mode:
```bash
python inference.py --checkpoint checkpoints/rnn_gru_bahdanau/best_model.pt
```

#### Translate a single sentence:
```bash
python inference.py \
  --checkpoint checkpoints/rnn_gru_bahdanau/best_model.pt \
  --sentence "你好，世界！"
```

#### Translate a file:
```bash
python inference.py \
  --checkpoint checkpoints/transformer_base/best_model.pt \
  --input data/test.jsonl \
  --output results/translations.txt \
  --beam_size 5
```

### 4. Evaluation

#### Evaluate a single model:
```bash
python evaluate.py \
  --checkpoint checkpoints/rnn_gru_bahdanau/best_model.pt \
  --test_file data/test.jsonl \
  --output_dir results/rnn_eval \
  --beam_size 5
```



## Evaluation Metrics

- **BLEU-1, BLEU-2, BLEU-3, BLEU-4**: N-gram based translation quality
- **Perplexity**: Model confidence
- **Training time**: Convergence speed
- **Inference latency**: Translation speed

## Expected Results

### RNN Models
- Additive attention typically performs best
- Teacher forcing helps training stability
- Beam search improves BLEU by ~1-2 points

### Transformer Models
- Absolute positional encoding usually better for MT
- LayerNorm and RMSNorm perform similarly
- Larger models generally achieve higher BLEU
- Much faster training than RNN (parallel computation)



## References

1. Bahdanau et al. (2015) - "Neural Machine Translation by Jointly Learning to Align and Translate"
2. Vaswani et al. (2017) - "Attention Is All You Need"
3. Luong et al. (2015) - "Effective Approaches to Attention-based Neural Machine Translation"

## License

This project is for educational purposes as part of the NLP course.


