import math
from itertools import islice

import pytest
import torch
import torch.nn as nn

from src.data import load_config
from src.dataset import create_dataloaders
from src.model import ChessGPT
from src.tokenizer import load_vocab
from src.train import (
    set_seed,
    get_device,
    create_optimizer,
    create_scheduler,
    train_one_epoch,
    evaluate
)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason='CUDA unavailable'
)
def test_training():
    config = load_config()
    config['training']['warmup_steps'] = 2
    config['training']['log_interval'] = 1

    set_seed(config['seed'])
    device = get_device()

    stoi, _ = load_vocab(config)
    pad_id = stoi[config['tokenizer']['pad_token']]

    train_loader, val_loader, _ = create_dataloaders(config)

    model = ChessGPT(config).to(device)
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, 10, config)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    scaler = torch.amp.GradScaler('cuda', enabled=True)

    train_loss = train_one_epoch(
        model,
        islice(train_loader, 10),
        optimizer,
        scheduler,
        criterion,
        scaler,
        device,
        config
    )

    val_loss, perplexity = evaluate(
        model,
        islice(val_loader, 2),
        criterion,
        device,
        config
    )

    assert math.isfinite(train_loss)
    assert math.isfinite(val_loss)
    assert math.isfinite(perplexity)
    assert scheduler.last_epoch > 0

    print(f'Train loss: {train_loss:.4f}')
    print(f'Val loss: {val_loss:.4f}')
    print(f'Perplexity: {perplexity:.2f}')
    print(f'Scheduler steps: {scheduler.last_epoch}')