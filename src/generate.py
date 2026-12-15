import chess
import torch
import torch.nn.functional as F

from src.data import load_config
from src.tokenizer import load_vocab, encode
from src.evaluate import load_trained_model
from src.train import get_device, set_seed


def get_legal_move_ids(board, stoi):
    return [stoi[move.uci()] for move in board.legal_moves]


@torch.no_grad()
def get_next_logits(model, token_ids, device):
    input_ids = torch.tensor(
        [token_ids],
        dtype = torch.long,
        device = device
    )
    logits = model(input_ids)
    return logits[0, -1, :]

def sample_next_token(logits, temperature, top_k, legal_ids=None):
    if legal_ids is not None:
        if not legal_ids:
            raise ValueError('No legal move')

        masked_logits = torch.full_like(logits, float('-inf'))
        masked_logits[legal_ids] = logits[legal_ids]
        logits = masked_logits
    new_logits = logits / temperature
    top_values, top_indices = torch.topk(new_logits, top_k)
    probs = F.softmax(top_values, dim = -1)
    sampled_idx = torch.multinomial(probs, num_samples = 1)
    next_id = top_indices[sampled_idx].item()
    return next_id

def generate_game(model, stoi, itos, device, config,
                  legal_move_masking=True):

    generation_cfg = config['generation']
    temperature = generation_cfg['temperature']
    top_k = generation_cfg['top_k']
    max_new_tokens = generation_cfg['max_new_tokens']

    board = chess.Board()
    token_ids = [stoi[config['tokenizer']['bos_token']]]
    moves = []
    illegal_move = None

    for _ in range(min(max_new_tokens, model.block_size)):
        if board.is_game_over():
            break

        logits = get_next_logits(model, token_ids, device)
        legal_ids = get_legal_move_ids(board, stoi)

        next_id = sample_next_token(
            logits,
            temperature,
            top_k,
            legal_ids if legal_move_masking else None
        )

        next_move = itos[next_id]

        if next_id not in legal_ids:
            illegal_move = next_move
            break

        board.push_uci(next_move)
        moves.append(next_move)
        token_ids.append(next_id)

    return moves, illegal_move

def main():
    config = load_config()
    set_seed(config['seed'])

    device = get_device()
    stoi, itos = load_vocab(config)
    model = load_trained_model(config, device)

    for masking in [False, True]:
        moves, illegal_move = generate_game(
            model, stoi, itos, device, config, masking
        )

        print(f'\nMode: {"Masked" if masking else "Raw"}')
        print(' '.join(moves))
        print(f'Legal moves: {len(moves)}')
        print(f'Illegal move: {illegal_move}')


if __name__ == '__main__':
    main()