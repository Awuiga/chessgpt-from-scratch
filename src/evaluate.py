import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from src.data import load_config
from src.dataset import create_dataloaders
from src.model import ChessGPT
from src.tokenizer import load_vocab
from src.train import get_device

def load_trained_model(config, device):
    checkpoint_dir = Path(config['paths']['checkpoint_dir'])
    checkpoint_path = checkpoint_dir / 'best_model.pt'
    if not checkpoint_path.exists():
        raise FileNotFoundError
    checkpoint = torch.load(checkpoint_path, map_location = device, weights_only = True)
    model = ChessGPT(checkpoint['config']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

def evaluate_model(model, test_loader, criterion, device, config):
    vocab_size = config['tokenizer']['vocab_size']
    mixed_precision = config['training']['mixed_precision']
    top_k = config['evaluation']['top_k']
    amp_enabled = mixed_precision and device.type == 'cuda'

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_top1 = 0
    correct_top5 = 0

    if device.type == 'cuda':
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.no_grad():
        progress = tqdm(test_loader, desc = 'test')
        for input_ids, targets in progress:
            input_ids = input_ids.to(device)
            targets = targets.to(device)

            with torch.autocast(
                device_type = device.type,
                dtype = torch.float16,
                enabled = amp_enabled
            ):
                logits = model(input_ids)
                loss = criterion(
                    logits.reshape(-1, vocab_size),
                    targets.reshape(-1)
                )

            predictions = logits.argmax(dim = -1)
            mask = targets != criterion.ignore_index

            correct_top1 += ((predictions == targets) & mask).sum().item()

            num_tokens = mask.sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

            top5_predictions = logits.topk(top_k, dim = -1).indices
            result = (top5_predictions == targets.unsqueeze(-1))
            top5_correct = result.any(dim = -1)
            correct_top5 += (top5_correct & mask).sum().item()

    if device.type == 'cuda':
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    top1_accuracy = correct_top1 / total_tokens
    top5_accuracy = correct_top5 / total_tokens
    tokens_per_second = total_tokens / elapsed_time

    metrics = {
        'test_loss': avg_loss,
        'perplexity': perplexity,
        'top1_accuracy': top1_accuracy,
        'top5_accuracy': top5_accuracy,
        'tokens_per_second': tokens_per_second,
        'total_tokens': total_tokens,
        'elapsed_time': elapsed_time
    }

    return metrics

def count_parameters(model):
    total_params = 0
    trainable_params = 0
    for parameter in model.parameters():
        total_params += parameter.numel()
        if parameter.requires_grad:
            trainable_params += parameter.numel()
    return total_params, trainable_params

def save_metrics(metrics, config):
    results_dir = Path(config['paths']['results_dir'])
    metrics_path = results_dir / 'test_metrics.json'
    results_dir.mkdir(parents = True, exist_ok = True)
    with open(metrics_path, 'w', encoding = 'utf-8')as file:
        json.dump(metrics, file, indent = 2)

def main():
    config = load_config()
    pad_token = config['tokenizer']['pad_token']
    device = get_device()
    stoi, _ = load_vocab(config)
    pad_id = stoi[pad_token]
    _, _, test_loader = create_dataloaders(config)
    model = load_trained_model(config, device)
    criterion = nn.CrossEntropyLoss(ignore_index = pad_id)
    metrics = evaluate_model(model, test_loader, criterion, device, config)
    total_params, trainable_params = count_parameters(model)
    metrics['total_params'] = total_params
    metrics['trainable_params'] = trainable_params
    save_metrics(metrics, config)

    print(f"Test loss: {metrics['test_loss']:.4f}")
    print(f"Perplexity: {metrics['perplexity']:.2f}")
    print(f"Top-1 accuracy: {metrics['top1_accuracy']:.2%}")
    print(f"Top-5 accuracy: {metrics['top5_accuracy']:.2%}")
    print(f"Parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Speed: {metrics['tokens_per_second']:.2f} tokens/s")

if __name__ == '__main__':
    main()