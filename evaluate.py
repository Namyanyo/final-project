"""
Evaluation script for NMT models
Calculate BLEU scores and other metrics
"""
import os
import argparse
import json
import torch
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
import nltk

from inference import Translator


try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


def calculate_bleu(references, hypotheses, smoothing=True):
    """
    Calculate corpus-level BLEU score
    Args:
        references: List of reference translations (each is a list of tokens)
        hypotheses: List of hypothesis translations (each is a list of tokens)
        smoothing: Whether to use smoothing function
    Returns:
        BLEU scores (BLEU-1, BLEU-2, BLEU-3, BLEU-4)
    """

    references = [[ref] for ref in references]

    # Calculate BLEU with different n-gram weights
    if smoothing:
        smooth = SmoothingFunction().method1
    else:
        smooth = None

    bleu1 = corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0), smoothing_function=smooth)
    bleu2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    bleu3 = corpus_bleu(references, hypotheses, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth)
    bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    return {
        'BLEU-1': bleu1,
        'BLEU-2': bleu2,
        'BLEU-3': bleu3,
        'BLEU-4': bleu4
    }


def evaluate_model(checkpoint_path, test_file, vocab_dir, output_dir=None,
                   max_len=100, beam_size=1, device='cpu'):
    """
    Evaluate model on test set
    Args:
        checkpoint_path: Path to model checkpoint
        test_file: Path to test data (JSONL format with 'chinese' and 'english' fields)
        vocab_dir: Directory containing vocabulary files
        output_dir: Directory to save results
        max_len: Maximum translation length
        beam_size: Beam size for decoding
        device: Device to use
    """
    # Create translator
    print("Loading model...")
    translator = Translator(checkpoint_path, vocab_dir, device)

    # Load test data
    print(f"Loading test data from {test_file}...")
    test_data = []
    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            test_data.append(json.loads(line))

    print(f"Number of test samples: {len(test_data)}")

    # Translate
    print("Translating test set...")
    hypotheses = []
    references = []
    sources = []

    for item in tqdm(test_data):
        # Support both data formats
        if 'chinese' in item and 'english' in item:
            source = item['chinese']
            reference = item['english']
        elif 'zh' in item and 'en' in item:
            source = item['zh']
            reference = item['en']
        else:
            raise ValueError(f"Unsupported data format: {item.keys()}")


        translation = translator.translate_sentence(source, max_len, beam_size)

   
        ref_tokens = word_tokenize(reference.lower())
        hyp_tokens = word_tokenize(translation.lower())

        references.append(ref_tokens)
        hypotheses.append(hyp_tokens)
        sources.append(source)

    # Calculate BLEU scores
    print("\nCalculating BLEU scores...")
    bleu_scores = calculate_bleu(references, hypotheses)

    print("\n" + "=" * 50)
    print("BLEU Scores:")
    print("=" * 50)
    for metric, score in bleu_scores.items():
        print(f"{metric}: {score * 100:.2f}")

    # Calculate sentence-level BLEU for analysis
    smooth = SmoothingFunction().method1
    sentence_bleus = []
    for ref, hyp in zip(references, hypotheses):
        sb = sentence_bleu([ref], hyp, smoothing_function=smooth)
        sentence_bleus.append(sb)

    avg_sentence_bleu = sum(sentence_bleus) / len(sentence_bleus)
    print(f"\nAverage sentence-level BLEU: {avg_sentence_bleu * 100:.2f}")

    # Save results
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        translations_file = os.path.join(output_dir, 'translations.jsonl')
        with open(translations_file, 'w', encoding='utf-8') as f:
            for src, ref, hyp, sb in zip(sources, references, hypotheses, sentence_bleus):
                result = {
                    'source': src,
                    'reference': ' '.join(ref),
                    'hypothesis': ' '.join(hyp),
                    'sentence_bleu': sb
                }
                f.write(json.dumps(result, ensure_ascii=False) + '\n')

        # Save BLEU scores
        scores_file = os.path.join(output_dir, 'bleu_scores.json')
        with open(scores_file, 'w', encoding='utf-8') as f:
            scores_dict = {
                'corpus_bleu': bleu_scores,
                'average_sentence_bleu': avg_sentence_bleu,
                'num_samples': len(test_data),
                'checkpoint': checkpoint_path,
                'beam_size': beam_size
            }
            json.dump(scores_dict, f, indent=2)

        print(f"\nResults saved to {output_dir}")

    return bleu_scores, hypotheses, references


def compare_models(checkpoint_paths, test_file, vocab_dir, output_file=None,
                   max_len=100, beam_size=1, device='cpu'):
    """
    Compare multiple models on the same test set
    """
    results = {}

    for checkpoint_path in checkpoint_paths:
        print(f"\n{'=' * 60}")
        print(f"Evaluating: {checkpoint_path}")
        print('=' * 60)

        model_name = os.path.basename(os.path.dirname(checkpoint_path))

        bleu_scores, _, _ = evaluate_model(
            checkpoint_path, test_file, vocab_dir, None,
            max_len, beam_size, device
        )

        results[model_name] = bleu_scores


    print("\n" + "=" * 60)
    print("Model Comparison:")
    print("=" * 60)

    print(f"{'Model':<30} {'BLEU-1':<10} {'BLEU-2':<10} {'BLEU-3':<10} {'BLEU-4':<10}")
    print("-" * 70)

    for model_name, scores in results.items():
        print(f"{model_name:<30} "
              f"{scores['BLEU-1'] * 100:<10.2f} "
              f"{scores['BLEU-2'] * 100:<10.2f} "
              f"{scores['BLEU-3'] * 100:<10.2f} "
              f"{scores['BLEU-4'] * 100:<10.2f}")

    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        print(f"\nComparison results saved to {output_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate NMT model')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (or comma-separated paths for comparison)')
    parser.add_argument('--test_file', type=str, required=True,
                        help='Path to test data (JSONL format)')
    parser.add_argument('--vocab_dir', type=str, default='data/vocab',
                        help='Directory containing vocabulary files')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory to save evaluation results')

    parser.add_argument('--max_len', type=int, default=100,
                        help='Maximum translation length')
    parser.add_argument('--beam_size', type=int, default=1,
                        help='Beam size for decoding')

    parser.add_argument('--compare', action='store_true',
                        help='Compare multiple models (provide comma-separated checkpoint paths)')
    parser.add_argument('--no_cuda', action='store_true',
                        help='Disable CUDA')

    args = parser.parse_args()

    if torch.cuda.is_available() and not args.no_cuda:
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() and not args.no_cuda:
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")

    if args.compare:
        checkpoint_paths = [p.strip() for p in args.checkpoint.split(',')]
        output_file = os.path.join(args.output_dir, 'comparison.json') if args.output_dir else None

        compare_models(checkpoint_paths, args.test_file, args.vocab_dir,
                      output_file, args.max_len, args.beam_size, device)
    else:
        evaluate_model(args.checkpoint, args.test_file, args.vocab_dir,
                      args.output_dir, args.max_len, args.beam_size, device)


if __name__ == '__main__':
    main()
