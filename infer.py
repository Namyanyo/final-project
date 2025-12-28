"""
Inference script for NMT models
One-click translation for trained models
"""
import os
import argparse
import torch
import pickle
import json

from models.rnn_nmt import create_rnn_model
from models.transformer_nmt import create_transformer_model
from utils.preprocess import DataPreprocessor


class Translator:
    """Translator class for inference"""

    def __init__(self, checkpoint_path, vocab_dir, device='cpu'):
        self.device = device

        # Load checkpoint
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.args = argparse.Namespace(**checkpoint['args'])

        # Load vocabularies
        print("Loading vocabularies...")
        preprocessor = DataPreprocessor()
        src_vocab_path = os.path.join(vocab_dir, 'src_vocab.pkl')
        tgt_vocab_path = os.path.join(vocab_dir, 'tgt_vocab.pkl')
        preprocessor.load_vocab(src_vocab_path, tgt_vocab_path)

        self.preprocessor = preprocessor
        self.src_vocab = preprocessor.src_vocab
        self.tgt_vocab = preprocessor.tgt_vocab

        # Create model
        print("Creating model...")
        if self.args.model_type == 'rnn':
            self.model = create_rnn_model(
                src_vocab_size=len(self.src_vocab),
                tgt_vocab_size=len(self.tgt_vocab),
                embed_dim=self.args.embed_dim,
                hidden_dim=self.args.hidden_dim,
                num_layers=self.args.num_layers,
                rnn_type=self.args.rnn_type,
                attention_type=self.args.attention_type,
                dropout=0.0,  
                device=device
            )
        else:  
            self.model = create_transformer_model(
                src_vocab_size=len(self.src_vocab),
                tgt_vocab_size=len(self.tgt_vocab),
                d_model=self.args.d_model,
                num_heads=self.args.num_heads,
                d_ff=self.args.d_ff,
                num_layers=self.args.num_layers,
                max_len=getattr(self.args, 'max_len', 100),
                dropout=0.0,
                pos_encoding=self.args.pos_encoding,
                norm_type=self.args.norm_type,
                device=device
            )

        # Load model weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"Model loaded successfully!")
        print(f"Model type: {self.args.model_type}")
        print(f"Source vocabulary size: {len(self.src_vocab)}")
        print(f"Target vocabulary size: {len(self.tgt_vocab)}")

    def translate_sentence(self, sentence, max_len=100, beam_size=1):
        """
        Translate a single Chinese sentence to English
        Args:
            sentence: Chinese sentence string
            max_len: Maximum translation length
            beam_size: Beam size (1 for greedy decoding)
        Returns:
            Translated English sentence
        """

        src_tokens = self.preprocessor.tokenize_chinese(sentence)
        src_indices = self.src_vocab.encode(src_tokens)

        src_indices = [1] + src_indices + [2]

    
        src_tensor = torch.tensor(src_indices).unsqueeze(0).to(self.device)  # [1, seq_len]
        src_lengths = torch.tensor([len(src_indices)]).to(self.device)

        src_mask = torch.ones_like(src_tensor).to(self.device)

        # Translate
        with torch.no_grad():
            if self.args.model_type == 'rnn':
                output = self.model.translate(src_tensor, src_lengths, max_len, beam_size)
            else: 
                output = self.model.translate(src_tensor, src_mask, max_len, beam_size)


        output_indices = output[0].cpu().tolist()


        output_indices = [idx for idx in output_indices if idx not in [0, 1, 2]]

        output_tokens = self.tgt_vocab.decode(output_indices)
        translation = ' '.join(output_tokens)

        return translation

    def translate_batch(self, sentences, max_len=100, beam_size=1):
        """Translate multiple sentences"""
        translations = []
        for sentence in sentences:
            translation = self.translate_sentence(sentence, max_len, beam_size)
            translations.append(translation)
        return translations

    def translate_file(self, input_file, output_file, max_len=100, beam_size=1):
        """
        Translate sentences from a file
        Input file format: one Chinese sentence per line or JSONL with 'chinese' field
        """
        print(f"Translating from {input_file}...")
        sentences = []
        if input_file.endswith('.jsonl'):
            with open(input_file, 'r', encoding='utf-8') as f:
                for line in f:
                    data = json.loads(line)
                    sentences.append(data['chinese'])
        else:
            with open(input_file, 'r', encoding='utf-8') as f:
                sentences = [line.strip() for line in f if line.strip()]

        translations = []
        for i, sentence in enumerate(sentences):
            translation = self.translate_sentence(sentence, max_len, beam_size)
            translations.append(translation)

            if (i + 1) % 10 == 0:
                print(f"Translated {i + 1}/{len(sentences)} sentences")

        with open(output_file, 'w', encoding='utf-8') as f:
            for translation in translations:
                f.write(translation + '\n')

        print(f"Translation completed! Output saved to {output_file}")

        return translations


def main():
    parser = argparse.ArgumentParser(description='Translate Chinese to English using trained NMT model')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--vocab_dir', type=str, default='data/vocab',
                        help='Directory containing vocabulary files')

    parser.add_argument('--input', type=str, default=None,
                        help='Input file path (optional)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file path (optional)')
    parser.add_argument('--sentence', type=str, default=None,
                        help='Single sentence to translate (optional)')

    parser.add_argument('--max_len', type=int, default=100,
                        help='Maximum translation length')
    parser.add_argument('--beam_size', type=int, default=1,
                        help='Beam size (1 for greedy decoding)')

    parser.add_argument('--no_cuda', action='store_true',
                        help='Disable CUDA')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"Using device: {device}")
    translator = Translator(args.checkpoint, args.vocab_dir, device)

    if args.sentence:
        print(f"\nSource: {args.sentence}")
        translation = translator.translate_sentence(args.sentence, args.max_len, args.beam_size)
        print(f"Translation: {translation}")

    elif args.input and args.output:
        translator.translate_file(args.input, args.output, args.max_len, args.beam_size)

    else:
        print("\n" + "=" * 50)
        print("Interactive Translation Mode")
        print("Enter Chinese sentences to translate (or 'quit' to exit)")
        print("=" * 50 + "\n")

        while True:
            try:
                sentence = input("Chinese > ").strip()

                if sentence.lower() in ['quit', 'exit', 'q']:
                    break

                if not sentence:
                    continue

                translation = translator.translate_sentence(sentence, args.max_len, args.beam_size)
                print(f"English  > {translation}\n")

            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")


if __name__ == '__main__':
    main()
