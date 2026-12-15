import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from src.data import load_config
from src.tokenizer import load_vocab, encode

def load_split(split, config):
    processed_dir = config['data']['processed_dir']
    file_path = Path(processed_dir) / f'{split}.json'
    with open(file_path, 'r', encoding = 'utf-8')as file:
        games = json.load(file)
    return games

class ChessDataset(Dataset):
    def __init__(self, games, stoi, config):
        super().__init__()

        games_encoded = []
        self.block_size = config['model']['block_size']
        self.pad_id = stoi[config['tokenizer']['pad_token']]
        self.bos_id = stoi[config['tokenizer']['bos_token']]
        for game in games:
            game_encoded = encode(game, stoi)
            games_encoded.append(game_encoded)
        self.games = games_encoded

    def __len__(self):
        return len(self.games)

    def __getitem__(self, idx):

        game = self.games[idx]
        if len(game) > self.block_size:
            game = game[:self.block_size]
        input_ids = [self.bos_id] + game[:-1]
        targets = list(game)
        pad_length = self.block_size - len(input_ids)
        input_ids = input_ids + [self.pad_id] * pad_length
        targets = targets + [self.pad_id] * pad_length
        input_ids = torch.tensor(input_ids, dtype = torch.long)
        targets = torch.tensor(targets, dtype = torch.long)
        
        return input_ids, targets

def create_dataloaders(config):
    stoi, _ = load_vocab(config)
    batch_size = config['training']['batch_size']
    num_workers = config['training']['num_workers']

    train_games = load_split('train', config)
    val_games = load_split('val', config)
    test_games = load_split('test', config)

    train_dataset = ChessDataset(train_games, stoi, config)
    val_dataset = ChessDataset(val_games, stoi, config)
    test_dataset = ChessDataset(test_games, stoi, config)

    train_loader = DataLoader(
        train_dataset,
        batch_size = batch_size,
        shuffle = True,
        num_workers = num_workers,
        pin_memory = True,
        drop_last = False
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size = batch_size,
        shuffle = False,
        num_workers = num_workers,
        pin_memory = True,
        drop_last = False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size = batch_size,
        shuffle = False,
        num_workers = num_workers,
        pin_memory = True,
        drop_last = False
    )

    return train_loader, val_loader, test_loader