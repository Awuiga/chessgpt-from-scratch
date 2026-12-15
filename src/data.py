import io
import json
import random
from pathlib import Path

import chess.pgn
import yaml
from datasets import load_dataset
from tqdm import tqdm

def load_config(path = "config.yaml"):

    with open(path, encoding = 'utf-8')as file:
        config = yaml.safe_load(file)

    return config

def load_games(config):

    seed = config['seed']
    data_config = config['data']
    dataset_name = data_config['dataset_name']
    dataset_split = data_config['dataset_split']
    streaming = data_config['streaming']
    shuffle_buffer = data_config['shuffle_buffer']

    dataset = load_dataset(dataset_name, split = dataset_split, streaming = streaming)
    dataset = dataset.shuffle(seed = seed, buffer_size = shuffle_buffer)

    return dataset

def parse_game(movetext):

    pgn = io.StringIO(movetext)
    game = chess.pgn.read_game(pgn)
    if game is None or game.errors:
        return None
    moves = []
    for move in game.mainline_moves():
        moves.append(move.uci())

    return moves

def collect_games(dataset, config):

    data_config = config['data']
    num_games = data_config['num_games']
    min_plies = data_config['min_plies']
    max_plies = data_config['max_plies']
    progress = tqdm(total = num_games)
    games = []
    for data in dataset:
        moves = parse_game(data['movetext'])
        if moves is None or len(moves) < min_plies:
            continue
        if len(moves) > max_plies:
            moves = moves[:max_plies]
        games.append(moves)
        progress.update(1)
        if len(games) >= num_games:
            break
    progress.close()

    return games

def split_games(games, config):

    seed = config['seed']
    data_config = config['data']
    train_size = data_config['train_size']
    val_size = data_config['val_size']
    test_size = data_config['test_size']
    rng = random.Random(seed)
    rng.shuffle(games)
    if len(games) < train_size + val_size + test_size:
        raise ValueError
    train_games = games[:train_size]
    val_games = games[train_size:train_size + val_size]
    test_games = games[train_size + val_size:train_size + val_size + test_size]

    return train_games, val_games, test_games

def save_games(train_games, val_games, test_games, config):

    processed_dir = Path(config['data']['processed_dir'])
    processed_dir.mkdir(parents = True, exist_ok = True)

    splits = {
    'train.json': train_games,
    'val.json': val_games,
    'test.json': test_games
    }
    for filename, games in splits.items():
        with open(processed_dir / filename, 'w', encoding = 'utf-8')as file:
            json.dump(games, file)

def main():

    config = load_config(path = "config.yaml")
    dataset = load_games(config)
    collect_game = collect_games(dataset, config)
    train_games, val_games, test_games = split_games(collect_game, config)
    save_game = save_games(train_games, val_games, test_games, config)

if __name__ == '__main__':
    main()