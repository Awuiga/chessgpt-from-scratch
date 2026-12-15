import json
import random
from pathlib import Path

import chess
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.data import load_config
from src.dataset import create_dataloaders
from src.tokenizer import load_vocab
from src.evaluate import load_trained_model
from src.generate import generate_game, get_legal_move_ids
from src.train import get_device, set_seed


def build_legal_mask(targets, stoi, itos, pad_id):

    B, T = targets.shape
    vocab_size = len(stoi)

    legal_mask = torch.zeros(
        B, T, vocab_size,
        dtype = torch.bool
    )

    for b in range(B):
        board = chess.Board()

        for t in range(T):
            target_id = targets[b, t].item()

            if target_id == pad_id:
                break

            legal_ids = get_legal_move_ids(board, stoi)
            legal_mask[b, t, legal_ids] = True

            board.push_uci(itos[target_id])

    return legal_mask


def compute_batch_metrics(logits, targets, legal_mask, pad_id):

    valid_mask = targets != pad_id

    logits = logits[valid_mask].float()
    targets = targets[valid_mask]
    legal_mask = legal_mask[valid_mask]

    num_tokens = targets.numel()

    raw_predictions = logits.argmax(dim = -1)
    raw_correct = (raw_predictions == targets).sum().item()

    raw_legal = legal_mask.gather(
        -1, raw_predictions.unsqueeze(-1)
    ).sum().item()

    masked_logits = logits.masked_fill(
        ~legal_mask, float('-inf')
    )

    masked_predictions = masked_logits.argmax(dim = -1)

    masked_correct = (
        masked_predictions == targets
    ).sum().item()

    masked_legal = legal_mask.gather(
        -1, masked_predictions.unsqueeze(-1)
    ).sum().item()

    probs = F.softmax(logits, dim = -1)
    legal_mass = (probs * legal_mask).sum().item()

    random_correct = (
        1.0 / legal_mask.sum(dim = -1)
    ).sum().item()

    return {
        'num_tokens': num_tokens,
        'raw_correct': raw_correct,
        'masked_correct': masked_correct,
        'raw_legal': raw_legal,
        'masked_legal': masked_legal,
        'legal_mass': legal_mass,
        'random_correct': random_correct
    }


@torch.no_grad()
def benchmark_predictions(model, test_loader, stoi, itos,
                          device, config):

    pad_id = stoi[config['tokenizer']['pad_token']]
    mixed_precision = config['training']['mixed_precision']
    amp_enabled = mixed_precision and device.type == 'cuda'

    model.eval()

    totals = {
        'num_tokens': 0,
        'raw_correct': 0,
        'masked_correct': 0,
        'raw_legal': 0,
        'masked_legal': 0,
        'legal_mass': 0.0,
        'random_correct': 0.0
    }

    progress = tqdm(test_loader, desc = 'Benchmark predictions')

    for input_ids, targets in progress:

        legal_mask = build_legal_mask(
            targets, stoi, itos, pad_id
        ).to(device)

        input_ids = input_ids.to(device)
        targets = targets.to(device)

        with torch.autocast(
            device_type = device.type,
            dtype = torch.float16,
            enabled = amp_enabled
        ):
            logits = model(input_ids)

        batch_metrics = compute_batch_metrics(
            logits, targets, legal_mask, pad_id
        )

        for key in totals:
            totals[key] += batch_metrics[key]

        progress.set_postfix(
            raw = totals['raw_correct'] / totals['num_tokens'],
            masked = totals['masked_correct'] / totals['num_tokens'],
            legal = totals['raw_legal'] / totals['num_tokens']
        )

    total_tokens = totals['num_tokens']

    return {
        'total_tokens': total_tokens,
        'random_accuracy': totals['random_correct'] / total_tokens,
        'raw_accuracy': totals['raw_correct'] / total_tokens,
        'masked_accuracy': totals['masked_correct'] / total_tokens,
        'raw_legal_rate': totals['raw_legal'] / total_tokens,
        'raw_illegal_rate': 1 - totals['raw_legal'] / total_tokens,
        'masked_legal_rate': totals['masked_legal'] / total_tokens,
        'legal_probability_mass': totals['legal_mass'] / total_tokens
    }


def generate_random_game(max_new_tokens):

    board = chess.Board()
    moves = []

    for _ in range(max_new_tokens):
        if board.is_game_over():
            break

        move = random.choice(list(board.legal_moves))

        moves.append(move.uci())
        board.push(move)

    return moves, None


@torch.no_grad()
def benchmark_generation(model, stoi, itos, device, config):

    num_games = config['evaluation']['num_generation_games']

    max_new_tokens = min(
        config['generation']['max_new_tokens'],
        model.block_size
    )

    results = {}

    for mode in ['random', 'raw', 'masked']:

        total_moves = 0
        illegal_games = 0
        failed_prefixes = []
        completed_games = 0

        progress = tqdm(
            range(num_games),
            desc = f'Generation: {mode}'
        )

        for _ in progress:

            if mode == 'random':
                moves, illegal_move = generate_random_game(
                    max_new_tokens
                )
            else:
                moves, illegal_move = generate_game(
                    model,
                    stoi,
                    itos,
                    device,
                    config,
                    legal_move_masking = mode == 'masked'
                )

            total_moves += len(moves)

            if illegal_move is not None:
                illegal_games += 1
                failed_prefixes.append(len(moves))
            else:
                completed_games += 1

            progress.set_postfix(
                illegal_games = illegal_games
            )

        results[mode] = {
            'num_games': num_games,
            'avg_legal_moves': total_moves / num_games,
            'illegal_games': illegal_games,
            'illegal_game_rate': illegal_games / num_games,
            'games_without_illegal_moves': completed_games,
            'avg_moves_before_failure': (
                sum(failed_prefixes) / len(failed_prefixes)
                if failed_prefixes else None
            )
        }

    return results


def save_benchmark(results, config):

    results_dir = Path(config['paths']['results_dir'])
    results_dir.mkdir(parents = True, exist_ok = True)

    results_path = results_dir / 'benchmark.json'

    with open(results_path, 'w', encoding = 'utf-8') as file:
        json.dump(results, file, indent = 2)


def main():

    config = load_config()
    set_seed(config['seed'])

    device = get_device()

    stoi, itos = load_vocab(config)
    _, _, test_loader = create_dataloaders(config)

    model = load_trained_model(config, device)

    prediction_metrics = benchmark_predictions(
        model, test_loader, stoi, itos, device, config
    )

    generation_metrics = benchmark_generation(
        model, stoi, itos, device, config
    )

    results = {
        'prediction_metrics': prediction_metrics,
        'generation_metrics': generation_metrics
    }

    save_benchmark(results, config)

    print('\nPrediction benchmark')

    print(f"Random accuracy: {prediction_metrics['random_accuracy']:.2%}")
    print(f"Raw accuracy: {prediction_metrics['raw_accuracy']:.2%}")
    print(f"Masked accuracy: {prediction_metrics['masked_accuracy']:.2%}")
    print(f"Raw legal rate: {prediction_metrics['raw_legal_rate']:.2%}")
    print(f"Raw illegal rate: {prediction_metrics['raw_illegal_rate']:.2%}")
    print(f"Masked legal rate: {prediction_metrics['masked_legal_rate']:.2%}")
    print(f"Legal probability mass: {prediction_metrics['legal_probability_mass']:.2%}")

    print('\nGeneration benchmark')

    for mode, metrics in generation_metrics.items():

        print(f'\nMode: {mode}')
        print(f"Games: {metrics['num_games']}")
        print(f"Average legal moves: {metrics['avg_legal_moves']:.2f}")
        print(f"Illegal games: {metrics['illegal_games']}")
        print(f"Illegal game rate: {metrics['illegal_game_rate']:.2%}")


if __name__ == '__main__':
    main()