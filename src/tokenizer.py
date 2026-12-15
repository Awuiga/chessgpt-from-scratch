import json
from pathlib import Path

import chess

from src.data import load_config

def generate_normal_moves():

    moves = []
    for from_square in chess.SQUARES:
        for to_square in chess.SQUARES:
            if from_square == to_square:
                continue
            from_x = chess.square_file(from_square)
            from_y = chess.square_rank(from_square)

            to_x = chess.square_file(to_square)
            to_y = chess.square_rank(to_square)

            dx = abs(to_x - from_x)
            dy = abs(to_y - from_y)

            if dx == 0 or dy == 0 or dx == dy or (dx, dy) in [(1, 2), (2, 1)]:
                from_name = chess.square_name(from_square)
                to_name = chess.square_name(to_square)
                moves.append(from_name + to_name)
    return moves

def generate_promotion_moves():

    moves = []
    promotions = ['q', 'r', 'b', 'n']
    rank_pairs = [(6, 7), (1, 0)]
    for from_rank, to_rank in rank_pairs:
        for from_file in range(8):
            for offset in [-1, 0, 1]:
                to_file = from_file + offset
                if to_file < 0 or to_file > 7:
                    continue
                from_square = chess.square(from_file, from_rank)
                to_square = chess.square(to_file, to_rank)

                from_name = chess.square_name(from_square)
                to_name = chess.square_name(to_square)

                for promotion in promotions:

                    moves.append(from_name + to_name + promotion)
    return moves

def build_vocab(config):

    pad_token = config['tokenizer']['pad_token']
    bos_token = config['tokenizer']['bos_token']
    tokens = [pad_token, bos_token]
    tokens.extend(generate_normal_moves())
    tokens.extend(generate_promotion_moves())
    stoi = {token: idx for idx, token in enumerate(tokens)}
    itos = {idx: token for idx, token in enumerate(tokens)}

    return stoi, itos

def encode(moves, stoi):

    ids = []
    for move in moves:
        ids.append(stoi[move])

    return ids

def decode(ids, itos):
    
    moves = []
    for id in ids:
        moves.append(itos[id])

    return moves

def save_vocab(stoi, config):

    vocab_path = config['tokenizer']['vocab_path']
    vocab_object = Path(vocab_path)
    vocab_object.parent.mkdir(parents = True, exist_ok = True)
    with vocab_object.open('w', encoding = 'utf-8')as file:
        json.dump(stoi, file, ensure_ascii=False, indent=2)

def load_vocab(config):
    vocab_path = config['tokenizer']['vocab_path']
    vocab_path = Path(vocab_path)
    with open(vocab_path, 'r', encoding = 'utf-8')as file:
        stoi = json.load(file)
    itos = {idx: token for token, idx in stoi.items()}
    return stoi, itos

def main():
    config = load_config()
    stoi, itos = build_vocab(config)
    vocab_size = config['tokenizer']['vocab_size']
    if len(stoi) != vocab_size or len(itos) != vocab_size:
        raise ValueError

    save_vocab(stoi, config)

if __name__ == '__main__':
    main()