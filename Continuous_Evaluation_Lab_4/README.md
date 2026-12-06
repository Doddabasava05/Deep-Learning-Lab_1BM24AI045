# Lab Program 4 — AG News Multi-Kernel 1D CNN

## Objective
Build a multi-kernel 1D CNN for AG News topic classification, compare it with a mean-pooled embedding baseline, and evaluate a student-designed extension through an ablation study.

## Dataset
The program loads `fancyzhx/ag_news` from the Hugging Face Hub using the `datasets` library. The dataset contains 120,000 training examples and 7,600 test examples across four labels:

| Label | Topic |
|---:|---|
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

A stratified 10% validation split is created from the training split. The official test split is kept separate for final evaluation.

## Models and ablation

1. **Mean Pooled Embedding Baseline** — averages non-padding token embeddings and feeds the result to a classifier.
2. **Multi-Kernel 1D CNN** — applies parallel Conv1D branches with kernel sizes 3, 4, and 5. Each branch uses global max pooling; branch features are concatenated for classification.
3. **Gated Multi-Kernel 1D CNN (student-designed extension)** — uses the same convolution branches, but learns a softmax gate over the pooled branch representations and forms a weighted fusion.

The key ablation is **Multi-Kernel CNN vs Gated Multi-Kernel CNN**. These models share the same dataset split, tokenizer/vocabulary, embedding size, kernel sizes, training settings, and evaluation procedure. The gating mechanism is the added extension being tested.

## Implementation details

- Tokenization: lowercase regex word tokenization.
- Vocabulary: up to 30,000 tokens, built from training text only.
- Maximum sequence length: 128 tokens.
- Embedding dimension: 128.
- Convolution output channels per branch: 128.
- Batch size: 128.
- Optimizer: Adam, learning rate 0.001.
- Epochs: 5 by default.
- Dropout: 0.3.
- Device: CUDA when available, otherwise CPU.

All default settings can be changed through command-line arguments.

## Setup

Activate the project's virtual environment (for example, `.venv-gpu`) and install the additional dependencies:

```powershell
python -m pip install -r .\Program_4\requirements.txt
```

PyTorch is intentionally not listed in this requirements file so that an existing CUDA-enabled installation is not overwritten. If PyTorch is not installed, install the build appropriate for your machine from https://pytorch.org/get-started/locally/.

## Run

From the repository root:

```powershell
python .\Program_4\01_agnews_multikernel_cnn.py
```

To verify the pipeline quickly on smaller subsets before running the full experiment:

```powershell
python .\Program_4\01_agnews_multikernel_cnn.py --quick --epochs 2
```

The first run downloads AG News from the Hugging Face Hub. An internet connection is required for the initial download.

## Outputs

The program writes outputs to `Program_4/outputs/`:

- `vocabulary.json`
- model checkpoints (`*.pth`)
- `experiment_summary.csv`
- `training_history.csv`
- per-model classification reports (`*_classification_report.txt`)
- per-model train/validation curves (`*_training_curves.png`)
- `test_accuracy_comparison.png`
- `gated_cnn_confusion_matrix.png`

## Interpreting the ablation

Compare the test accuracy and macro-F1 of the standard multi-kernel CNN against the gated multi-kernel CNN. Report the measured difference in percentage points. Do not assume the extension improves performance; describe the observed result from the run. The mean-pooled baseline provides a simpler reference model.

## Reproducibility and data hygiene

- A fixed random seed is used for the split and model runs.
- The vocabulary is built only from the training subset to avoid validation/test leakage.
- Validation is taken from the original training split; the official test split is used only for final evaluation.
- Dataset files are cached by Hugging Face and are not copied into the repository by this program.
