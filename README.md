# Mini Project 2 · A character-level GPT on Tiny Shakespeare

A decoder-only Transformer (GPT-like), written from scratch in PyTorch and trained to predict the next character of Shakespeare's text. Everything is in one notebook: [`MP2_LanguageModel.ipynb`](MP2_LanguageModel.ipynb), saved with its outputs.

## What is implemented

| Part | Content |
| --- | --- |
| 1 · Data | `CharDataset`: 65-character vocabulary, sliding windows of 128 characters, targets shifted by one; 90 % / 10 % train/validation split of the text |
| 2 · Embeddings | `GPTConfig`; learnable token (`WTE`) and position (`WPE`) embeddings |
| 3 · Attention | scaled dot-product attention with a causal mask; multi-head causal self-attention |
| 4 · Block | MLP (`D → 4D → D`, GELU); pre-LayerNorm Transformer block with residual connections |
| 5 · Model | full GPT, cross-entropy loss, generation (greedy or sampling with temperature) |
| 6 · Training | Adam training loop; a first run of a small model on a laptop |
| 7 · GPU training | warmup + cosine learning-rate decay, gradient clipping, mixed precision, checkpoints on Google Drive (resume after a disconnect), validation loss and perplexity on the whole validation set, experiments |

## How to run

1. Open the notebook in Google Colab and choose a GPU runtime (the runs below used a T4).
2. Run Parts 1–5 and cells 6.1–6.2, skip the small run of 6.3, then run Part 7. The text is downloaded automatically; Google Drive is mounted to store checkpoints in `MyDrive/mp2_checkpoints`.

Training times on a T4: E1 7 min, E2 79 min (stopped by the 75-minute budget, then resumed), E3 4 min, E4 27 min.

## Results

Best checkpoint of each run (lowest validation loss), evaluated on the whole validation set (every character predicted once):

| Run | Model | Training | Validation loss | Perplexity |
| --- | --- | --- | --- | --- |
| E1 | 6 layers, 6 heads, 384 dims (10.7M), dropout 0.2 | 5000 steps, batch 64, lr 1e-3 → 1e-4 | 1.494 | 4.46 |
| E2 | 12 layers, 8 heads, 768 dims (85.3M), dropout 0.1 | 6000 steps, batch 128, lr 3e-4 → 3e-5 | 1.546 | 4.69 |
| **E3** | as E1 | as E1, but 2500 steps | **1.476** | **4.37** |
| E4 | as E2, dropout 0.2 | as E2, but 2000 steps | 1.529 | 4.61 |

For comparison, on the same validation text: uniform guess 4.17 (perplexity 65), character frequencies only 3.35, previous character only 2.48.

Main observations:
- The 10.7M model beats the 85.3M reference model. With about one million training characters, the large model starts to overfit after about 1000 steps; at step 6000 its training loss is 0.116 and its validation loss 3.858, and its samples reproduce passages of *Richard II* word for word.
- Finishing the cosine decay before overfitting starts helps a little (E1 → E3).
- More dropout and a shorter run reduce the overfitting of the large model (E2 → E4), but it remains behind the smaller model.

Limitations: one seed per run; the best checkpoint is chosen on the same validation set that is reported; E4 changes several settings at once.

Sample from E3 (temperature 0.8), seed string "O God, O God!":

```
O God, O God! I am his ear, and in his birth.

TRANIO:
In in me; I hear, my lord:
And so far offer the greatest stands me well.

YORK:
What, rather man is a garlic very great death?
```

## Data

Tiny Shakespeare (`input.txt`, 1,115,394 characters) from [karpathy/char-rnn](https://github.com/karpathy/char-rnn). The dataset class is adapted from [karpathy/minGPT](https://github.com/karpathy/minGPT), as in the assignment template.
