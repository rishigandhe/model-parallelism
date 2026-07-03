# Pipeline Parallelism with PyTorch

A minimal, from-scratch implementation of **pipeline parallelism** for training a neural network on MNIST. The model is split across three stages, each running in its own process. Activations flow forward through queues while gradients flow backward — the same pattern used in large-scale distributed training systems like GPipe.

## What is pipeline parallelism?

In standard data parallelism, every GPU holds a full copy of the model and processes different batches. In **pipeline parallelism**, the model itself is partitioned across devices (or processes). Each stage runs a slice of the network:

```
Input → [Stage 1] → [Stage 2] → [Stage 3] → Loss
              ↑           ↑           ↑
              └───────────┴───────────┘
                    gradients
```

While stage 3 computes the loss on microbatch *n*, stage 2 can forward microbatch *n+1*, and stage 1 can forward microbatch *n+2*. This overlaps compute across stages instead of leaving earlier stages idle.

This project implements that overlap using Python `multiprocessing.Queue` for inter-stage communication.

## Architecture

The full network is a 6-layer MLP for MNIST classification (784 → 10):

| Stage | Layers | Input → Output |
|-------|--------|----------------|
| Stage 1 | Linear(784→256), ReLU, Linear(256→128), ReLU | 784 → 128 |
| Stage 2 | Linear(128→64), ReLU, Linear(64→32), ReLU | 128 → 32 |
| Stage 3 | Linear(32→16), ReLU, Linear(16→10) | 32 → 10 |

Each stage runs as an independent process with its own model replica, optimizer, and weight checkpoint.

### Communication pattern

Four queues connect the stages:

```
Stage 1 ──fq12──▶ Stage 2 ──fq23──▶ Stage 3
Stage 1 ◀──bq12── Stage 2 ◀──bq23── Stage 3
         (forward)          (backward)
```

**Forward pass (per microbatch chunk of 4):**
1. Stage 1 reads data, runs forward, sends detached activations to stage 2 via `fq12`
2. Stage 2 re-attaches `requires_grad`, runs forward, sends to stage 3 via `fq23`
3. Stage 3 computes cross-entropy loss and backpropagates

**Backward pass (reverse order):**
1. Stage 3 sends input gradients to stage 2 via `bq23`
2. Stage 2 backpropagates and sends input gradients to stage 1 via `bq12`
3. Stage 1 backpropagates and runs `optimizer.step()` on all three stages

### Microbatching

Each optimizer step accumulates gradients over **4 microbatches** before updating weights. This fills the pipeline — while stage 3 processes microbatch 1, stages 1 and 2 can forward microbatches 2–4. Loss is scaled by `1/NUM_MICROBATCHES` so the effective learning rate stays correct.

## Project structure

```
pipeline.py          # Model, training, and testing logic
requirements.txt     # torch, torchvision
data/                # MNIST (auto-downloaded on first run)
stage{1,2,3}.pth     # Saved weights after training (gitignored)
```

## Getting started

**Requirements:** Python 3.10+, PyTorch, Torchvision

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python pipeline.py
```

On first run, MNIST is downloaded to `./data`. Training runs for 10 epochs, then evaluation prints test accuracy.

### Expected output

```
--- Starting Pipeline Training ---
Epoch 0 loss: 0.4218
Epoch 1 loss: 0.2129
...
Epoch 9 loss: 0.0377
--- Starting Pipeline Testing ---
Final Test Accuracy: 97.58%
```

## Configuration

Key constants at the top of `pipeline.py`:

| Constant | Default | Description |
|----------|---------|-------------|
| `NUM_MICROBATCHES` | 4 | Microbatches per pipeline fill before an optimizer step |
| `NUM_EPOCHS` | 10 | Training epochs |
| `BATCH_SIZE` | 50 | Samples per microbatch (chosen so total batches ÷ 4 = 0) |
| `TEST_BATCH_SIZE` | 1000 | Test set batch size |

`BATCH_SIZE` must be chosen so `(60000 // BATCH_SIZE) % NUM_MICROBATCHES == 0`. Otherwise stages deadlock waiting for batches that never arrive.

## Design decisions and gotchas

**DataLoader lives inside stage 1 only.** Passing a `DataLoader` to child processes via `multiprocessing.Process` fails on macOS (spawn start method) because PyTorch tensors can't be pickled across process boundaries. Stage 1 creates its own loader; stages 2 and 3 only receive a batch count.

**Detached activations, re-attached gradients.** Forward activations are `.detach()`'d before crossing queue boundaries (queues can't carry autograd graphs). The receiving stage calls `.requires_grad_(True)` to create a new leaf tensor, then backpropagates manually using gradients received from the next stage.

**Synchronous queues.** This is a simple reference implementation — each `queue.get()` blocks until the other stage sends data. Production systems use async scheduling (e.g. GPipe's 1F1B schedule) to reduce pipeline bubbles.

## Results

After 10 epochs on MNIST:

- **Test accuracy:** ~97.6%
- **Training time:** ~26 seconds on Apple Silicon (single machine, 3 CPU processes)

This is a correctness and educational demo, not a performance benchmark. The overhead of Python multiprocessing queues dominates for such a small model.

## References

- [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965) (Huang et al., 2018)
- [PyTorch Pipeline Parallelism docs](https://pytorch.org/docs/stable/pipeline.html)

## License

MIT
