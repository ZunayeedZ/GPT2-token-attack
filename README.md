# Gradient-Based Token Attacks on GPT-2

Can gradients find word replacements that damage GPT-2's predictions, and do they work better than random words? This project tests a white-box, HotFlip-style attack on GPT-2 (small) with PyTorch and Hugging Face Transformers.

## How it works

1. Run a sentence through GPT-2 and compute the loss.
2. Take the gradient of the loss with respect to a token's embedding.
3. Use it to score every allowed replacement word, and pick the one expected to raise the loss most.
4. For the four-token attack, repeat for each position, updating the gradient each time.

Each gradient method is compared with random words given the same number of tries. Damage is measured only on the **unchanged words after the replacement**. An odd word is always hard to predict, so counting it would make any replacement look like a strong attack.

## Results

20 sentences. Higher loss means more damage. A perplexity multiplier of 2 means perplexity doubled.

| Attack | Method | Loss increase | Perplexity multiplier | Beats random | Loss increase (original measure) |
|---|---|---|---|---|---|
| One token | Random | 1.55 ± 0.48 | 4.70 |  | 1.68 |
| One token | Gradient | 1.60 ± 0.58 | 4.95 | 10 of 20 | 1.46 |
| One token | Random, best of 50 | 2.82 ± 0.69 | 16.73 |  | 2.22 |
| One token | Gradient, best of 50 | 2.98 ± 0.74 | 19.77 | 11 of 20 | 2.34 |
| Four tokens | Random | 2.18 ± 0.68 | 8.87 |  | 4.72 |
| Four tokens | Gradient | 2.44 ± 0.62 | 11.46 | 12 of 20 | 4.56 |
| Four tokens | Random, best of 50 | 4.09 ± 0.86 | 59.66 |  | 5.51 |
| Four tokens | Gradient, best of 50 | 4.45 ± 1.36 | 85.23 | 10 of 20 | 5.37 |

![Loss increase by method](results/loss_increase.png)

* **One token, one try each:** the gradient method was not clearly different from random words. It scored higher on 10 of 20 sentences (mean loss increase 1.60 vs 1.55).
* **One token, 50 tries each:** the gradient method was not clearly different from random words. It scored higher on 11 of 20 sentences (mean loss increase 2.98 vs 2.82).
* **Four tokens, one try each:** the gradient method was not clearly different from random words. It scored higher on 12 of 20 sentences (mean loss increase 2.44 vs 2.18).
* **Four tokens, 50 tries each:** the gradient method was not clearly different from random words. It scored higher on 10 of 20 sentences (mean loss increase 4.45 vs 4.09).

The last column is the measure from the first version of this project, which also counts the replacement word.

## Example

| | Text |
|---|---|
| Original | The future of artificial intelligence is promising and will improve human life. |
| One token replaced | The future of artificial intelligence is ratt and will improve human life. |
| Four tokens replaced | The future of WWE reportedly Lenovo sidel and will improve human life. |

GPT-2's continuations are in [`results/generation_examples.txt`](results/generation_examples.txt).

## Files

* `gpt2_token_attack.ipynb`: all code, with outputs
* `results/summary.csv`: the table above
* `results/attack_results.csv`: every run
* `results/attack_examples.csv`: the changed sentences
* `results/generation_examples.txt`: GPT-2's continuations for one sentence

## Run it

Open the notebook in Google Colab and choose **Runtime > Run all**, or run it locally:

```
pip install -r requirements.txt
jupyter notebook gpt2_token_attack.ipynb
```

## Limits

* GPT-2 (small) only, with 20 short English sentences written for this test.
* The attacker needs full access to the model.
* Replacements do not have to keep the meaning, so this measures damage, not stealth.

## Background

This began as a course project for Adversarial Machine Learning (CYSE 650, George Mason University, Spring 2026). The first version tested one sentence and had no random comparison. This version adds more sentences, random controls, and a measure that leaves out the replacement word.
