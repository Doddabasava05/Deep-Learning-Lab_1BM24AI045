# Deep Learning Lab — Program 6

## Title
Comparison of SimpleRNN, LSTM and GRU on a Synthetic Memory Task, Gradient Stability, and Recurrent Sentiment Classification

## Objectives
1. Compare SimpleRNN, LSTM and GRU on a synthetic delayed-recall task.
2. Inspect gradient flow through time and study vanishing/exploding gradients.
3. Demonstrate gradient clipping using a controlled recurrent stability probe and clipped training updates.
4. Build a sentiment classifier with recurrent networks and correctly mask padded tokens.
5. Extend the classifier to a two-layer bidirectional GRU and compare predictive performance, parameter count and training time.

## Dataset
The sentiment experiment uses the IMDb Large Movie Review Dataset (`stanfordnlp/imdb`) from Hugging Face. It has 25,000 labelled training reviews, 25,000 labelled test reviews and an additional 50,000 unlabelled split. Labels are binary: 0 = negative and 1 = positive. A reproducible validation split is created from the labelled training split. Dataset card: https://huggingface.co/datasets/stanfordnlp/imdb

## Files
- `01_synthetic_memory_rnn.py`: delayed recall task with SimpleRNN, LSTM and GRU; temporal input-gradient profiles; gradient clipping; controlled vanishing/exploding gradient probe.
- `02_sentiment_recurrent_comparison.py`: IMDb sentiment classifier comparison using SimpleRNN, LSTM, GRU and a two-layer bidirectional GRU. Padded sequences are handled with `pack_padded_sequence`.
- `requirements.txt`: supporting Python packages. PyTorch is not pinned so the existing CUDA-enabled installation is preserved.

## Environment setup
Activate the existing lab GPU environment from the repository root:

```powershell
.\.venv-gpu\Scripts\Activate.ps1
```

Install supporting dependencies:

```powershell
python -m pip install -r .\Program_6\requirements.txt
```

The synthetic experiment and sentiment experiment automatically select CUDA when available. PyTorch is required; use the CUDA-enabled installation already configured for the lab laptop.

## Run Program 6

### 1. Synthetic memory task
Quick smoke test:

```powershell
python .\Program_6\01_synthetic_memory_rnn.py --quick --epochs 2
```

Full experiment:

```powershell
python .\Program_6\01_synthetic_memory_rnn.py --epochs 12 --sequence-length 15
```

The input sequence begins with a randomly chosen key symbol (one of eight classes) followed by repeated delay symbols. The default sequence length is 15, so the target must be retained across 14 delay steps. The network must classify the first symbol after processing the complete sequence. The script reports test accuracy, parameter counts, training time and gradient norms before clipping.

The temporal gradient plot shows how the loss gradient reaches each input timestep. A separate controlled *linear recurrence* probe uses recurrent gain below one and above one to isolate vanishing and exploding sensitivity. The exploding probe reports the global gradient norm before and after clipping. This linear probe is a stability demonstration, not a replacement for the SimpleRNN/LSTM/GRU classification experiment.

### 2. Sentiment classification
Quick pipeline test:

```powershell
python .\Program_6\02_sentiment_recurrent_comparison.py --quick --epochs 2
```

Full experiment:

```powershell
python .\Program_6\02_sentiment_recurrent_comparison.py --epochs 5
```

The four configurations are:
- SimpleRNN, one layer, unidirectional
- LSTM, one layer, unidirectional
- GRU, one layer, unidirectional
- GRU, two layers, bidirectional (the extension)

All configurations share the same vocabulary, split, maximum sequence length, embedding size, hidden size, batch size, optimiser and epoch count. `pack_padded_sequence` receives the true sequence lengths, so recurrent computation excludes padded positions. Training time is the accumulated time for training epochs and excludes dataset download, preprocessing and final test evaluation.

## Output files
The scripts save CSV summaries, model checkpoints and plots under `Program_6/outputs/`.

Synthetic memory outputs include:
- `synthetic_memory_summary.csv`
- `synthetic_memory_history.csv`
- `temporal_gradient_flow.png`
- `synthetic_memory_accuracy.png`
- `vanishing_exploding_probe.csv`
- `synthetic_simplernn.pth`, `synthetic_lstm.pth`, `synthetic_gru.pth`

Sentiment outputs include:
- `sentiment_model_comparison.csv`
- `sentiment_training_history.csv`
- `imdb_vocabulary.json`
- per-model best checkpoints and classification reports
- test-accuracy, parameter-count and training-time plots

Do not commit the downloaded dataset cache or the virtual environment. Keep generated reports and plots for lab evaluation. Model checkpoint files can be large; include them in Git only if your instructor requires them.

## Notes for fair comparison
- The synthetic sequence length and data split are identical for the three recurrent cells.
- The sentiment model comparison uses identical data splits and core hyperparameters.
- The bidirectional two-layer GRU has more trainable parameters by design; interpret its results alongside parameter count and training time.
- Quick mode validates the pipeline only. Use the full run for report results.
