"""
Data preprocessing utilities for Chinese-English NMT
"""
import json
import re
from collections import Counter
from typing import List, Tuple, Dict
import jieba
from nltk.tokenize import word_tokenize
import nltk

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class Vocabulary:
    """Vocabulary class for managing word-to-index mappings"""

    def __init__(self, min_freq=1):
        self.min_freq = min_freq
        self.word2idx = {'<pad>': 0, '<sos>': 1, '<eos>': 2, '<unk>': 3}
        self.idx2word = {0: '<pad>', 1: '<sos>', 2: '<eos>', 3: '<unk>'}
        self.word_freq = Counter()

    def build_vocab(self, sentences: List[List[str]]):
        """Build vocabulary from tokenized sentences"""

        for sentence in sentences:
            self.word_freq.update(sentence)

        idx = len(self.word2idx)
        for word, freq in self.word_freq.items():
            if freq >= self.min_freq and word not in self.word2idx:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1

    def encode(self, sentence: List[str]) -> List[int]:
        """Convert words to indices"""
        return [self.word2idx.get(word, self.word2idx['<unk>']) for word in sentence]

    def decode(self, indices: List[int]) -> List[str]:
        """Convert indices to words"""
        return [self.idx2word.get(idx, '<unk>') for idx in indices]

    def __len__(self):
        return len(self.word2idx)


class DataPreprocessor:
    """Main data preprocessing class"""

    def __init__(self, max_len=100, min_freq=2):
        self.max_len = max_len
        self.min_freq = min_freq
        self.src_vocab = None
        self.tgt_vocab = None

    def clean_text(self, text: str, is_chinese: bool = False) -> str:
        """Clean text by removing illegal characters"""

        text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)

        text = re.sub(r'\s+', ' ', text)

        return text.strip()

    def tokenize_chinese(self, text: str) -> List[str]:
        """Tokenize Chinese text using jieba"""
        text = self.clean_text(text, is_chinese=True)
        return list(jieba.cut(text))

    def tokenize_english(self, text: str) -> List[str]:
        """Tokenize English text using NLTK"""
        text = self.clean_text(text, is_chinese=False)
        tokens = word_tokenize(text.lower())
        return tokens

    def load_data(self, filepath: str) -> List[Dict[str, str]]:
        """Load JSONL data"""
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line))
        return data

    def filter_by_length(self, src_tokens: List[str], tgt_tokens: List[str]) -> bool:
        """Filter sentence pairs that are too long"""
        return len(src_tokens) <= self.max_len and len(tgt_tokens) <= self.max_len

    def process_dataset(self, data: List[Dict[str, str]], build_vocab: bool = False) -> List[Tuple[List[int], List[int]]]:
        """Process dataset: tokenize and convert to indices"""
        src_sentences = []
        tgt_sentences = []

        for item in data:

            if 'chinese' in item and 'english' in item:
                src_text = item['chinese']
                tgt_text = item['english']
            elif 'zh' in item and 'en' in item:
                src_text = item['zh']
                tgt_text = item['en']
            else:
                raise ValueError(f"Unsupported data format: {item.keys()}")

            src_tokens = self.tokenize_chinese(src_text)
            tgt_tokens = self.tokenize_english(tgt_text)

 
            if self.filter_by_length(src_tokens, tgt_tokens):
                src_sentences.append(src_tokens)
                tgt_sentences.append(tgt_tokens)
        if build_vocab:
            print("Building vocabularies...")
            self.src_vocab = Vocabulary(min_freq=self.min_freq)
            self.tgt_vocab = Vocabulary(min_freq=self.min_freq)

            self.src_vocab.build_vocab(src_sentences)
            self.tgt_vocab.build_vocab(tgt_sentences)

            print(f"Source vocabulary size: {len(self.src_vocab)}")
            print(f"Target vocabulary size: {len(self.tgt_vocab)}")

        # Convert to indices
        processed_pairs = []
        for src_tokens, tgt_tokens in zip(src_sentences, tgt_sentences):
            src_indices = self.src_vocab.encode(src_tokens)
            tgt_indices = self.tgt_vocab.encode(tgt_tokens)
            processed_pairs.append((src_indices, tgt_indices))

        return processed_pairs

    def save_vocab(self, src_vocab_path: str, tgt_vocab_path: str):
        """Save vocabularies to files"""
        import pickle

        with open(src_vocab_path, 'wb') as f:
            pickle.dump(self.src_vocab, f)

        with open(tgt_vocab_path, 'wb') as f:
            pickle.dump(self.tgt_vocab, f)

        print(f"Vocabularies saved to {src_vocab_path} and {tgt_vocab_path}")

    def load_vocab(self, src_vocab_path: str, tgt_vocab_path: str):
        """Load vocabularies from files"""
        import pickle

        with open(src_vocab_path, 'rb') as f:
            self.src_vocab = pickle.load(f)

        with open(tgt_vocab_path, 'rb') as f:
            self.tgt_vocab = pickle.load(f)

        print(f"Vocabularies loaded from {src_vocab_path} and {tgt_vocab_path}")


def main():
    """Example usage"""
    preprocessor = DataPreprocessor(max_len=100, min_freq=2)

    # Load and process training data
    train_data = preprocessor.load_data('data/train.jsonl')
    train_pairs = preprocessor.process_dataset(train_data, build_vocab=True)

    # Save vocabularies
    preprocessor.save_vocab('data/src_vocab.pkl', 'data/tgt_vocab.pkl')

    # Process validation and test data
    val_data = preprocessor.load_data('data/val.jsonl')
    val_pairs = preprocessor.process_dataset(val_data, build_vocab=False)

    test_data = preprocessor.load_data('data/test.jsonl')
    test_pairs = preprocessor.process_dataset(test_data, build_vocab=False)

    print(f"Training pairs: {len(train_pairs)}")
    print(f"Validation pairs: {len(val_pairs)}")
    print(f"Test pairs: {len(test_pairs)}")


if __name__ == '__main__':
    main()
