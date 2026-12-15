import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from src.data import load_config
from src.dataset import create_dataloaders
from src.model import ChessGPT
from src.tokenizer import load_vocab

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def create_optimizer(model, config):
    training_cfg = config['training']
    learning_rate = training_cfg['learning_rate']
    weight_decay = training_cfg['weight_decay']
    beta1 = training_cfg['beta1']
    beta2 = training_cfg['beta2']
    optimizer = AdamW(model.parameters(), lr = learning_rate, weight_decay = weight_decay, betas = (beta1, beta2))
    return optimizer

def create_scheduler(optimizer, total_steps, config):
    training_cfg = config['training']
    learning_rate = training_cfg['learning_rate']
    min_learning_rate = training_cfg['min_learning_rate']
    warmup_steps = training_cfg['warmup_steps']
    min_lr_ratio = min_learning_rate / learning_rate

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine_decay = (1 + math.cos(math.pi * progress)) / 2
        lr_multiplier = min_lr_ratio + (1 - min_lr_ratio) * cosine_decay
        return lr_multiplier

    if total_steps <= warmup_steps:
        raise ValueError
    else:
        scheduler = LambdaLR(optimizer, lr_lambda)

    return scheduler

def train_one_epoch(model, train_loader, optimizer, scheduler,
                    criterion, scaler, device, config):
    
    training_cfg = config['training']
    grad_clip = training_cfg['grad_clip']
    mixed_precision = training_cfg['mixed_precision']
    log_interval = training_cfg['log_interval']
    amp_enabled = mixed_precision and device.type == 'cuda'
    model.train()
    total_loss = 0.0
    total_tokens = 0
    progress = tqdm(train_loader, desc = 'training')
    for step, (input_ids, targets) in enumerate(progress):
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none = True)
        with torch.autocast(
            device_type = device.type,
            dtype = torch.float16,
            enabled = amp_enabled
        ):
            logits = model(input_ids)
            loss = criterion(logits.reshape(-1, config['tokenizer']['vocab_size']), targets.reshape(-1))
        num_tokens = (targets != criterion.ignore_index).sum().item()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm = grad_clip)

        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        new_scale = scaler.get_scale()
        if new_scale >= old_scale:
            scheduler.step()

        if (step + 1) % log_interval == 0:
            avg_loss = total_loss / total_tokens
            current_lr = optimizer.param_groups[0]['lr']
            progress.set_postfix(loss = avg_loss, lr = current_lr)
    return total_loss / total_tokens

def evaluate(model, val_loader, criterion, device, config):
    training_cfg = config['training']
    mixed_precision = training_cfg['mixed_precision']
    vocab_size = config['tokenizer']['vocab_size']
    amp_enabled = mixed_precision and device.type == 'cuda'

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for input_ids, targets in val_loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            with torch.autocast(
                device_type = device.type,
                dtype = torch.float16,
                enabled = amp_enabled
            ):
                logits = model(input_ids)
                loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
            num_tokens = (targets != criterion.ignore_index).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity

def save_checkpoint(model, optimizer, scheduler, scaler,
                    epoch, val_loss, config):

    checkpoint_dir = Path(config['paths']['checkpoint_dir'])
    checkpoint_dir.mkdir(parents = True, exist_ok = True)
    checkpoint_path = checkpoint_dir / 'best_model.pt'

    checkpoint = {
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'scaler_state_dict': scaler.state_dict(),
    'epoch': epoch,
    'config': config,
    'val_loss': val_loss,
    }
    torch.save(checkpoint, checkpoint_path)

def save_history(history, config):
    results_dir = Path(config['paths']['results_dir'])
    results_dir.mkdir(parents = True, exist_ok = True)
    history_path = results_dir / 'history.json'
    with open(history_path, 'w', encoding = 'utf-8')as file:
        json.dump(history, file, indent = 2)

def main():
    config = load_config()
    training_cfg = config['training']

    seed = config['seed']
    epochs = training_cfg['epochs']
    mixed_precision = training_cfg['mixed_precision']
    pad_token = config['tokenizer']['pad_token']

    set_seed(seed)
    device = get_device()
    stoi, _ = load_vocab(config)
    pad_id = stoi[pad_token]
    train_loader, val_loader, test_loader = create_dataloaders(config)
    model = ChessGPT(config).to(device)
    optimizer = create_optimizer(model, config)
    total_steps = len(train_loader) * epochs
    scheduler = create_scheduler(optimizer, total_steps, config)
    criterion = nn.CrossEntropyLoss(ignore_index = pad_id)
    amp_enabled = mixed_precision and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled = amp_enabled)
    best_val_loss = float('inf')
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_perplexity': [],
        'learning_rate': [],
        'epoch_time': []
    }
    for epoch in range(1, epochs + 1):
        start_time = time.perf_counter()

        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler,
                criterion, scaler, device, config)
        val_loss, val_perplexity = evaluate(model, val_loader, criterion, device, config)
        current_lr = optimizer.param_groups[0]['lr']

        end_time = time.perf_counter()

        epoch_time = (end_time - start_time)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_perplexity'].append(val_perplexity)
        history['learning_rate'].append(current_lr)
        history['epoch_time'].append(epoch_time)

        if best_val_loss > val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, scheduler, scaler,
                    epoch, val_loss, config)
            save_history(history, config)
            
        print(
        f'Epoch {epoch}/{epochs} | '
        f'Train loss: {train_loss:.4f} | '
        f'Val loss: {val_loss:.4f} | '
        f'Perplexity: {val_perplexity:.2f} | '
        f'LR: {current_lr:.6f} | '
        f'Time: {epoch_time:.2f}s'
        )


if __name__ == '__main__':
    main()