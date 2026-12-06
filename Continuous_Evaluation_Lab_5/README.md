# Deep Learning Lab — Program 5

## NumPy RNN, Backpropagation Through Time, and Spoken-Digit Classification

### Objectives

1. Implement a basic many-to-one vanilla RNN using NumPy.
2. Implement backpropagation through time (BPTT) manually.
3. Verify analytical gradients using central finite differences.
4. Visualize hidden-state evolution across MFCC time frames.
5. Classify spoken digits (0–9) using MFCC sequences.

## Dataset

This implementation uses the **Free Spoken Digit Dataset (FSDD)** by Jakobovski et al. The dataset contains WAV recordings of English digits 0–9. The original repository documents filenames in the form `digit_speaker_index.wav` and uses recording indices 0–4 for testing and 5–49 for training.

Dataset: https://github.com/Jakobovski/free-spoken-digit-dataset

License: Creative Commons Attribution-ShareAlike 4.0 International. Retain attribution and observe the dataset's license when redistributing prepared features or derived artifacts.

## Folder structure

```text
Program_5/
├── 01_prepare_mfcc.py
├── 02_numpy_rnn_bptt.py
├── README.md
├── requirements.txt
├── data/
│   ├── recordings/                 # FSDD WAV files (not committed)
│   └── mfcc_spoken_digits.npz      # prepared sequences (not committed)
└── outputs/
    ├── numpy_vanilla_rnn_spoken_digits.npz
    ├── training_history.csv
    ├── test_metrics.csv
    ├── training_curves.png
    ├── hidden_state_evolution.png
    └── confusion_matrix.png
```

## 1. Install dependencies

Activate your existing project environment if you wish. This program implements the RNN and BPTT in NumPy; it does not need PyTorch or CUDA.

```powershell
python -m pip install -r .\Program_5\requirements.txt
```

`librosa` and `soundfile` are needed only to convert FSDD WAV recordings into MFCC sequences. If you already have prepared MFCC sequences in the NPZ format described below, only NumPy and Matplotlib are needed.

## 2. Obtain FSDD WAV files

Clone the public dataset repository:

```powershell
git clone https://github.com/Jakobovski/free-spoken-digit-dataset.git
```

The recordings are in its `recordings` folder. You may put that folder at `Program_5/data/recordings`, or pass its actual location to the preparation script.

## 3. Prepare MFCC sequences

```powershell
python .\Program_5\01_prepare_mfcc.py --audio-dir .\Program_5\data\recordings
```

This extracts 13 MFCC coefficients per frame (sample rate 8 kHz, 25 ms window, 10 ms hop) and saves:

`Program_5/data/mfcc_spoken_digits.npz`

The preparation script preserves the FSDD split: recording indices 0–4 for test and 5–49 for training.

## 4. Run numerical gradient verification only

```powershell
python .\Program_5\02_numpy_rnn_bptt.py --grad-check-only
```

The script compares analytical gradients from BPTT with central finite-difference estimates for all scalar parameters in a small test network. It stops with an error if the maximum absolute error exceeds the configured tolerance.

## 5. Train and evaluate the RNN

```powershell
python .\Program_5\02_numpy_rnn_bptt.py --epochs 30
```

Optional settings:

```powershell
python .\Program_5\02_numpy_rnn_bptt.py --epochs 30 --hidden-size 64 --batch-size 32 --learning-rate 0.003 --patience 6
```

Alternatively, pass a prepared dataset elsewhere:

```powershell
python .\Program_5\02_numpy_rnn_bptt.py --data .\path\to\prepared_mfcc.npz
```

## Prepared MFCC NPZ format

The RNN program expects these arrays:

- `X_train`: float array `[N_train, T_train, n_mfcc]`
- `y_train`: integer labels `[N_train]`, values 0–9
- `lengths_train`: number of valid MFCC frames for each training sequence `[N_train]`
- `X_test`: float array `[N_test, T_test, n_mfcc]`
- `y_test`: integer labels `[N_test]`, values 0–9
- `lengths_test`: number of valid MFCC frames for each test sequence `[N_test]`

Sequences are zero-padded to the maximum sequence length within each split. The model masks padded timesteps during both the forward pass and BPTT. If all sequences are already fixed length, the `lengths_*` arrays can be omitted.

## Implementation notes

- RNN recurrence: `h_t = tanh(W_xh x_t + W_hh h_(t-1) + b_h)`
- Classification uses the final valid hidden state, then a linear layer and softmax.
- BPTT explicitly accumulates gradients backward through all valid timesteps.
- Gradient clipping is applied during training to limit exploding gradients.
- Adam is implemented directly in NumPy; no deep-learning framework performs the RNN calculations.
- Feature normalization is fitted only on the training portion, then applied to validation/test data.
- A stratified validation set is sampled from the official training split; the official test split is kept separate for final evaluation.
- Early stopping selects the parameter set with the best validation loss.

## Outputs

- `training_history.csv`: epoch-level train/validation losses and accuracies.
- `test_metrics.csv`: final test loss, accuracy, and macro-F1.
- `training_curves.png`: training and validation curves.
- `hidden_state_evolution.png`: hidden activations across frames for one test utterance.
- `confusion_matrix.png`: actual-vs-predicted digit counts.
- `numpy_vanilla_rnn_spoken_digits.npz`: learned RNN weights and feature-normalization statistics.

## Viva points

- **RNN:** a neural network that carries a hidden state across sequence timesteps.
- **BPTT:** applies the chain rule backward through the unrolled recurrent computation to calculate gradients for shared recurrent weights.
- **MFCC:** compact spectral features representing the short-time power spectrum on a perceptual mel scale.
- **Gradient check:** checks the manual gradient implementation against a numerical finite-difference approximation.
- **Hidden-state evolution:** shows how the internal representation changes as successive MFCC frames are processed.
