"""Prepare MFCC sequences from the Free Spoken Digit Dataset (FSDD).

Expected FSDD layout:
    <audio-dir>/recordings/0_jackson_0.wav
    <audio-dir>/recordings/1_jackson_0.wav
    ...

FSDD's documented split uses recording indices 0-4 for test and 5-49
for training. This script preserves that split and writes a padded NPZ file
that the NumPy RNN program can consume directly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_fsdd_filename(path: Path) -> tuple[int, str, int] | None:
    """Parse digit_speaker_index.wav; return None for unrelated files."""
    parts = path.stem.split("_")
    if len(parts) < 3:
        return None
    try:
        digit = int(parts[0])
        recording_index = int(parts[-1])
    except ValueError:
        return None
    if digit not in range(10):
        return None
    speaker = "_".join(parts[1:-1])
    return digit, speaker, recording_index


def pad_sequences(sequences: list[np.ndarray], feature_dim: int) -> tuple[np.ndarray, np.ndarray]:
    if not sequences:
        raise ValueError("No sequences were found for one of the dataset splits.")
    lengths = np.asarray([seq.shape[0] for seq in sequences], dtype=np.int32)
    max_length = int(lengths.max())
    padded = np.zeros((len(sequences), max_length, feature_dim), dtype=np.float32)
    for i, seq in enumerate(sequences):
        padded[i, : seq.shape[0], :] = seq.astype(np.float32)
    return padded, lengths


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert FSDD WAV files into padded MFCC sequences.")
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "recordings",
        help="Directory containing FSDD recordings/*.wav files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "mfcc_spoken_digits.npz",
        help="Output NPZ path consumed by 02_numpy_rnn_bptt.py.",
    )
    parser.add_argument("--sample-rate", type=int, default=8000)
    parser.add_argument("--n-mfcc", type=int, default=13)
    parser.add_argument("--n-fft", type=int, default=256)
    parser.add_argument("--hop-length", type=int, default=80, help="10 ms hop at 8 kHz.")
    parser.add_argument("--win-length", type=int, default=200, help="25 ms frame at 8 kHz.")
    args = parser.parse_args()

    if not args.audio_dir.exists():
        raise FileNotFoundError(
            f"Audio directory not found: {args.audio_dir}\n"
            "Download FSDD and point --audio-dir to its recordings folder."
        )

    try:
        import librosa
    except ImportError as exc:
        raise ImportError(
            "librosa is required only for WAV-to-MFCC preparation. Install it with: "
            "python -m pip install librosa soundfile"
        ) from exc

    wav_files = sorted(args.audio_dir.rglob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under {args.audio_dir}")

    train_sequences: list[np.ndarray] = []
    train_labels: list[int] = []
    test_sequences: list[np.ndarray] = []
    test_labels: list[int] = []
    skipped = 0

    print(f"Found {len(wav_files)} WAV files. Extracting {args.n_mfcc} MFCC coefficients...")

    for index, wav_path in enumerate(wav_files, start=1):
        parsed = parse_fsdd_filename(wav_path)
        if parsed is None:
            skipped += 1
            continue

        digit, _speaker, recording_index = parsed
        try:
            signal, _sr = librosa.load(
                str(wav_path), sr=args.sample_rate, mono=True
            )
            if signal.size == 0:
                skipped += 1
                continue
            mfcc = librosa.feature.mfcc(
                y=signal,
                sr=args.sample_rate,
                n_mfcc=args.n_mfcc,
                n_fft=args.n_fft,
                hop_length=args.hop_length,
                win_length=args.win_length,
            ).T
            if mfcc.shape[0] < 2 or not np.isfinite(mfcc).all():
                skipped += 1
                continue
        except Exception as exc:  # continue past an unreadable recording
            print(f"Skipping {wav_path.name}: {exc}")
            skipped += 1
            continue

        # FSDD's published split: indices 0-4 test; 5-49 train.
        if 0 <= recording_index <= 4:
            test_sequences.append(mfcc)
            test_labels.append(digit)
        else:
            train_sequences.append(mfcc)
            train_labels.append(digit)

        if index % 100 == 0 or index == len(wav_files):
            print(f"Processed {index}/{len(wav_files)} files...")

    if not train_sequences or not test_sequences:
        raise RuntimeError(
            "Could not create both train and test splits. Check that filenames follow "
            "digit_speaker_index.wav and that recording indices 0-49 are present."
        )

    x_train, lengths_train = pad_sequences(train_sequences, args.n_mfcc)
    x_test, lengths_test = pad_sequences(test_sequences, args.n_mfcc)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X_train=x_train,
        y_train=np.asarray(train_labels, dtype=np.int64),
        lengths_train=lengths_train,
        X_test=x_test,
        y_test=np.asarray(test_labels, dtype=np.int64),
        lengths_test=lengths_test,
        sample_rate=np.asarray(args.sample_rate),
        n_mfcc=np.asarray(args.n_mfcc),
    )

    print("\nMFCC preparation completed.")
    print(f"Training sequences: {len(train_labels)} | shape: {x_train.shape}")
    print(f"Testing sequences:  {len(test_labels)} | shape: {x_test.shape}")
    print(f"Skipped files:      {skipped}")
    print(f"Saved to:           {args.output}")


if __name__ == "__main__":
    main()
