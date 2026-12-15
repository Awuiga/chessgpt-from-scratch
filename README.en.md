# ChessGPT

[Русский](README.md) · **English** · [Model weights · 14.62 MB](https://github.com/Awuiga/chessgpt-from-scratch/releases/tag/v1.0.0) · [Benchmark results](results/benchmark.json)

I built a **3.65M-parameter decoder-only Transformer** in PyTorch to predict chess moves from game records. I wanted to see how often a model that sees only the move history chooses a legal move, and how much a legal move mask changes its predictions.

![ChessGPT replay of 64 sampled plies with legal move masking, including both kingside castles](assets/chessgpt_demo.gif)

*One sample from the epoch 4 checkpoint. Both sides use the same model with legal move masking, temperature 0.8 and top-k 20. The replay shows all 64 plies up to the sampling limit. No engine selected or corrected the moves.*

## What the model learned

On **680,329 test positions**, the model's first choice was legal **86.42%** of the time and matched the recorded move **28.90%** of the time. When the model had to continue its own game, **199 of 200** unmasked samples eventually produced an illegal move.

These tests ask different questions. Next-move prediction supplies the recorded history at every position. Free generation samples from a distribution and feeds each accepted move back into the model. A single illegal sample ends the sequence.

### Predicting the recorded move

| Method | Top-1 accuracy | Legal top-1 rate |
|:--|--:|--:|
| Random legal move | 6.27% expected | By construction |
| Raw model | 28.90% | 86.42% |
| Model with legal move masking | 32.28% | 100.00% |

<p>
  <img src="assets/accuracy.png" width="49%" alt="Next-move accuracy for random legal, raw and masked predictions">
  <img src="assets/legality.png" width="49%" alt="Top-1 legality on recorded test histories, raw 86.42% and masked 100%">
</p>

- **Random** averages the reciprocal of the number of legal moves at each position. This is the expected match rate of a uniform legal guess.
- **Raw** takes the highest logit across the entire vocabulary. Legal moves receive **69.77%** of the model's probability mass on average.
- **Masked** uses `python-chess` to replay the history and sets illegal logits to negative infinity before taking the maximum. This raises accuracy by **3.38 percentage points** with the same weights. The rules library guarantees legality.

### Generating from the initial position

[The benchmark](results/benchmark.json) ran 200 samples per mode. A **ply** is one move by one side. Generation stops at game over, the first illegal token or 64 plies. The rejected token does not count towards length.

| Method | Mean legal plies | Samples with an illegal move | Samples with no illegal move |
|:--|--:|--:|--:|
| Random legal | 63.825 | 0 | 200 |
| Raw | 25.985 | 199 | 1 |
| Masked | 63.680 | 0 | 200 |

<p align="center">
  <img src="assets/generation-length.png" width="64%" alt="Average legal generation length with a cap of 64 plies">
</p>

Random chooses uniformly from legal moves. Both model modes divide logits by a temperature of 0.8 and sample from the top 20 candidates using their softmax probabilities. In Masked mode, the legal action mask is applied first. A sample can finish legally before the limit, including by checkmate or draw.

### Two samples from the same checkpoint

The examples below come from one separate run of [`src.generate`](src/generate.py) with seed 42 on an RTX 2070. The entry point seeds once and runs Raw first, then Masked. They share a random number stream.

**Raw · 13 legal plies**

```text
e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5c6 d7c6
e1g1 f8d6 d2d4 e5d4 f3d4
```

Black then sampled `e5d4` again. The pawn had already left e5 and White's knight had just captured it on d4. The generator rejected the token and stopped.

<details>
<summary><strong>Masked · all 64 plies in the animation</strong></summary>

```text
e2e4 d7d6 d2d4 e7e6 g1f3 b8c6 d4d5 e6d5
e4d5 c6e7 f1d3 g8f6 c1g5 h7h6 g5h4 e7g6
h4g3 f8e7 e1g1 e8g8 b1c3 c7c6 d5c6 b7c6
f1e1 a7a5 c3a4 c8g4 d3e2 g4f3 e2f3 d8b6
b2b3 f6h5 c2c4 e7g5 c4c5 b6c5 a4c5 d6c5
a1c1 a8b8 d1d2 g5e3 e1e3 f7f6 e3d3 b8e8
c1e1 e8e5 e1e5 f6e5 g3e5 f8c8 e5g3 h5f6
g1f1 f6e4 d2c2 c8b8 f3e4 g8f7 f2f3 f7e7
```

White and Black castle on plies 19 and 20. The final position is still playable.

</details>

## Architecture

[ChessGPT](src/model.py) sees only move IDs. It receives no board tensor, engine scores or player ratings. It maps a batch of shape `[B, T]` to logits of shape `[B, T, 1970]` for up to 128 positions.

| Component | Implementation |
|:--|:--|
| Decoder | 4 pre-norm residual blocks, width 256 |
| Multi-head causal self-attention | 8 heads × 32 channels, bias-free Q/K/V and output projections |
| Position | Rotary positional embeddings (RoPE) applied to query and key pairs, base 10,000 |
| Attention kernel | PyTorch scaled dot-product attention (SDPA) with `is_causal=True` |
| Feed-forward network | SwiGLU with hidden width 682, computed as `SiLU(gate) * up` followed by a down projection |
| Normalization | RMSNorm before each sublayer and once before the output head, ε = 10⁻⁵ |
| Regularization | Dropout 0.1 during training |
| Weight tying | Input embedding and output projection share one parameter tensor |
| Parameters | 3,650,304 trainable |

## Games and tokenization

[Data preparation](src/data.py) streams the train split of [Lichess standard chess games](https://huggingface.co/datasets/Lichess/standard-chess-games) with a 20,000-game shuffle buffer. It parses the main line of each PGN, skips parse errors and games shorter than 20 plies, and keeps up to the first 128 plies. A second seeded shuffle splits 100,000 accepted games.

| Saved split | Games | Target moves excluding padding |
|:--|--:|--:|
| Train | 80,000 | 5,457,724 |
| Validation | 10,000 | 682,137 |
| Test | 10,000 | 680,329 |

No complete UCI sequence occurred in more than one split. One 23-ply sequence appeared twice in training. In one case, all 22 plies of a validation game matched the start of a 24-ply training game. Positions, openings and players may overlap.

[The tokenizer](src/tokenizer.py) enumerates 1,792 geometric moves, 176 promotion moves and two special tokens, `[PAD]` and `[BOS]`. Each UCI move is one token, including promotions such as `e7e8q`. This fixed vocabulary describes possible displacements. The current position determines which moves are legal.

```text
Input     [BOS]  e2e4  e7e5  g1f3  [PAD] …
Target    e2e4   e7e5  g1f3  b8c6  [PAD] …
```

## Training and evaluation

[Training](src/train.py) minimizes next-token cross-entropy, ignoring padding. The data loader shuffles games each epoch. On CUDA, training uses FP16 autocast and gradient scaling. Gradients are unscaled before clipping. The learning rate scheduler advances after successful optimizer steps.

| [Configuration](config.yaml) | Value |
|:--|:--|
| Seed / batch size | 42 / 32 games |
| Epochs / optimizer steps | 4 / 10,000 |
| AdamW | β₁ = 0.9, β₂ = 0.95, weight decay 0.1 |
| Learning rate | 500 linear warmup steps to 3 × 10⁻⁴, then cosine decay to 3 × 10⁻⁵ |
| Maximum gradient norm | 1.0 |
| Checkpoint selection | Lowest validation loss at the end of an epoch |

<p>
  <img src="assets/loss.png" width="49%" alt="Training and validation cross-entropy at four epochs">
  <img src="assets/perplexity.png" width="49%" alt="Validation perplexity falling from 39.99 to 19.26">
</p>

| Epoch | Train loss | Validation loss | Validation perplexity | End-of-epoch LR | Time |
|--:|--:|--:|--:|--:|--:|
| 1 | 4.7582 | 3.6887 | 39.99 | 2.71534 × 10⁻⁴ | 66.92 s |
| 2 | 3.5448 | 3.2093 | 24.76 | 1.76148 × 10⁻⁴ | 66.44 s |
| 3 | 3.2408 | 3.0232 | 20.56 | 7.35670 × 10⁻⁵ | 66.28 s |
| 4 | 3.1059 | 2.9578 | 19.26 | 3.00000 × 10⁻⁵ | 66.84 s |

<p align="center">
  <img src="assets/learning-rate.png" width="64%" alt="Four measured learning rates, one per epoch end">
</p>

[The training log](results/history.json) contains four learning rate snapshots. The warmup occurs before the first snapshot. The epoch timers total **266.48 seconds**, including validation and excluding checkpoint writes. Validation improved at every epoch, so the final checkpoint is from epoch 4.

| [Unmasked test evaluation](results/test_metrics.json) | Result |
|:--|--:|
| Cross-entropy per target move | 2.9606 |
| Perplexity, exp(mean cross-entropy) | 19.31 |
| Top-1 / top-5 accuracy | 28.90% / 60.04% |
| Batched evaluation throughput | 230,457 target moves/s |
| Timed test pass | 2.952 s |

Throughput counts non-padding targets in a batched evaluation pass. Autoregressive sampling processes a growing prefix at each step and has a different cost.

## Reproduction

Run the commands from the repository root in a fresh working copy. Training, evaluation and benchmarking write to the same filenames as the archived results. Save a copy of `results/` first if you want to compare runs.

### Environment

The checkpoint and generation examples were checked with Python 3.13.2, PyTorch 2.14.1+cu126, `chess` 1.11.2 and `datasets` 5.2.0. [Requirements](requirements.txt) pin the installed versions, including the CUDA 12.6 build of PyTorch.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pytest -q tests/test_model.py
python -m src.tokenizer
```

For Bash, activate with `source .venv/bin/activate`. The tokenizer builds the vocabulary offline. The seven model tests cover shapes, finite values and gradients, shared weights, causality, deterministic evaluation and the context limit.

### Generate a game with the published weights

After setting up the environment and building the vocabulary, download [`best_model.pt`](https://github.com/Awuiga/chessgpt-from-scratch/releases/download/v1.0.0/best_model.pt) from [release v1.0.0](https://github.com/Awuiga/chessgpt-from-scratch/releases/tag/v1.0.0). Save it as `checkpoints/best_model.pt` in a fresh copy. Keep any existing training checkpoint separate.

```bash
python -m src.generate
```

The 14.62 MB file contains the original FP32 weights and configuration. It works with [`load_trained_model()`](src/evaluate.py). You can generate moves without downloading any games or training the model. The CLI runs Raw and Masked in that order regardless of `generation.legal_move_masking`. Samples may vary across devices and PyTorch versions.

### Train from scratch and evaluate

```bash
python -m src.data
python -m src.train
python -m src.evaluate
python -m src.benchmark
python -m src.generate
```

- **Data** requires network access. The local Hugging Face cache records a single [Lichess revision](https://huggingface.co/datasets/Lichess/standard-chess-games/tree/de4e636eddf568a9394cc01fb0b9e1da04a6babf) during data preparation, `de4e636eddf568a9394cc01fb0b9e1da04a6babf`. The saved move lists contain no revision ID, and `src.data` does not pin the revision for future runs. Reuse the original processed splits when available.
- **Training** starts from scratch. On each improvement, it writes `checkpoints/best_model.pt` and the history through that epoch. Validation runs once per epoch regardless of `training.eval_interval`.
- **Evaluation and benchmarking** load all three processed splits, the vocabulary and the checkpoint. The separate CUDA training test, `python -m pytest -q tests/test_training.py`, runs ten training batches on a fresh model and requires the prepared data.

The repository includes the recorded metrics and visualizations. The processed games and full training checkpoint stay local. The release excludes optimizer, scheduler and gradient scaler state.

## Project layout

```text
├── assets/           Six charts in both languages and the 3D replay
├── results/          history.json, test_metrics.json, benchmark.json
├── src/
│   ├── data.py       Stream, parse, truncate and split games
│   ├── tokenizer.py  Build the UCI vocabulary
│   ├── dataset.py    Shift, pad and batch move sequences
│   ├── model.py      Decoder, attention, rotary embeddings and feed-forward layers
│   ├── train.py      Optimization, validation and checkpointing
│   ├── evaluate.py   Test loss, perplexity, accuracy and throughput
│   ├── benchmark.py  Legal baselines and generation comparisons
│   └── generate.py   Raw and masked sampling
├── tests/            Model tests and a short CUDA training test
├── config.yaml
└── requirements.txt
```

## Conclusions and limits

The model predicts recorded human moves more often than a uniform legal guess. Legal masking improves the match rate and lets sampling continue without illegal moves. Even the random legal baseline nearly reaches the length cap, so length alone says little about move quality.

Accuracy measures agreement with a single recorded continuation. Several moves may be reasonable. **These results do not measure playing strength or Elo.** The experiment covers one training run, a 128-ply context and short rollouts from the initial position. It includes no search or engine-based evaluation.

## Sources and credits

[Lichess publishes its game database under CC0](https://database.lichess.org/). [python-chess](https://github.com/niklasf/python-chess#license) supplies PGN parsing, board state and legal moves under GPL-3.0-or-later. The board and pieces were modeled for this replay. The charts and animation use [DejaVu fonts](https://dejavu-fonts.github.io/License.html) rendered into the images. No font files or third-party 3D assets are bundled.

Codex assisted with documentation, charts, checkpoint verification, the inference export and the animated replay. All reported training, test and benchmark metrics come from the original JSON files.
