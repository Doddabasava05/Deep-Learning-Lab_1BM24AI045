"""Implement 2-D convolution and max-pooling using NumPy only."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROGRAM_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROGRAM_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _pair(value, name: str) -> tuple[int, int]:
    """Convert an integer or a 2-tuple into a validated pair."""
    if isinstance(value, int):
        pair = (value, value)
    elif isinstance(value, tuple) and len(value) == 2:
        pair = (int(value[0]), int(value[1]))
    else:
        raise TypeError(f"{name} must be an int or a pair of ints")
    if pair[0] <= 0 or pair[1] <= 0:
        raise ValueError(f"{name} values must be positive")
    return pair


def conv2d_numpy(
    image: np.ndarray,
    kernel: np.ndarray,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
) -> np.ndarray:
    """Perform valid 2-D cross-correlation (CNN-style convolution).

    This is the operation commonly called convolution in deep-learning
    libraries; the kernel is not flipped before applying it.
    Input and kernel are two-dimensional arrays (single channel).
    """
    image = np.asarray(image, dtype=np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)
    if image.ndim != 2 or kernel.ndim != 2:
        raise ValueError("image and kernel must both be 2-D arrays")

    stride_h, stride_w = _pair(stride, "stride")
    if isinstance(padding, int):
        pad_h = pad_w = padding
    elif isinstance(padding, tuple) and len(padding) == 2:
        pad_h, pad_w = int(padding[0]), int(padding[1])
    else:
        raise TypeError("padding must be an int or a pair of ints")
    if pad_h < 0 or pad_w < 0:
        raise ValueError("padding cannot be negative")

    padded = np.pad(
        image,
        ((pad_h, pad_h), (pad_w, pad_w)),
        mode="constant",
        constant_values=0,
    )

    height, width = padded.shape
    kernel_h, kernel_w = kernel.shape
    if height < kernel_h or width < kernel_w:
        raise ValueError("kernel is larger than the padded input")

    output_h = (height - kernel_h) // stride_h + 1
    output_w = (width - kernel_w) // stride_w + 1
    output = np.zeros((output_h, output_w), dtype=np.float32)

    for row in range(output_h):
        for col in range(output_w):
            row_start = row * stride_h
            col_start = col * stride_w
            window = padded[
                row_start : row_start + kernel_h,
                col_start : col_start + kernel_w,
            ]
            output[row, col] = np.sum(window * kernel)

    return output


def max_pool2d_numpy(
    image: np.ndarray,
    pool_size: int | tuple[int, int] = 2,
    stride: int | tuple[int, int] | None = None,
    padding: int = 0,
) -> np.ndarray:
    """Perform 2-D max-pooling on a single-channel 2-D array."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("image must be a 2-D array")

    pool_h, pool_w = _pair(pool_size, "pool_size")
    if stride is None:
        stride_h, stride_w = pool_h, pool_w
    else:
        stride_h, stride_w = _pair(stride, "stride")
    if padding < 0:
        raise ValueError("padding cannot be negative")

    # Negative-infinity padding ensures padded pixels never win a max.
    padded = np.pad(
        image,
        ((padding, padding), (padding, padding)),
        mode="constant",
        constant_values=-np.inf,
    )

    height, width = padded.shape
    if height < pool_h or width < pool_w:
        raise ValueError("pool window is larger than the padded input")

    output_h = (height - pool_h) // stride_h + 1
    output_w = (width - pool_w) // stride_w + 1
    output = np.zeros((output_h, output_w), dtype=np.float32)

    for row in range(output_h):
        for col in range(output_w):
            row_start = row * stride_h
            col_start = col * stride_w
            window = padded[
                row_start : row_start + pool_h,
                col_start : col_start + pool_w,
            ]
            output[row, col] = np.max(window)

    return output


def output_size(
    input_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
) -> int:
    """Calculate one spatial output dimension."""
    return (input_size + 2 * padding - kernel_size) // stride + 1


def main() -> None:
    # A small example image makes the arithmetic easy to inspect.
    image = np.array(
        [
            [1, 2, 0, 1, 3, 2],
            [4, 6, 1, 2, 1, 0],
            [2, 1, 3, 5, 2, 1],
            [0, 2, 4, 1, 3, 2],
            [1, 3, 2, 0, 4, 5],
            [2, 1, 0, 3, 2, 4],
        ],
        dtype=np.float32,
    )

    edge_kernel = np.array(
        [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
        dtype=np.float32,
    )

    conv_valid = conv2d_numpy(image, edge_kernel, stride=1, padding=0)
    conv_same = conv2d_numpy(image, edge_kernel, stride=1, padding=1)
    conv_stride2 = conv2d_numpy(image, edge_kernel, stride=2, padding=1)
    kernel_5x5 = np.ones((5, 5), dtype=np.float32) / 25.0
    conv_kernel5 = conv2d_numpy(image, kernel_5x5, stride=1, padding=0)
    pooled = max_pool2d_numpy(conv_same, pool_size=2, stride=2)

    print("INPUT IMAGE (6x6):\n", image)
    print("\n3x3 EDGE KERNEL:\n", edge_kernel)
    print("\nConvolution: kernel=3, stride=1, padding=0")
    print("Output shape:", conv_valid.shape)
    print(conv_valid)
    print("\nConvolution: kernel=3, stride=1, padding=1")
    print("Output shape:", conv_same.shape)
    print(conv_same)
    print("\nConvolution: kernel=3, stride=2, padding=1")
    print("Output shape:", conv_stride2.shape)
    print(conv_stride2)
    print("\nConvolution: kernel=5x5 averaging filter, stride=1, padding=0")
    print("Output shape:", conv_kernel5.shape)
    print(conv_kernel5)
    print("\nMax pooling: window=2, stride=2")
    print("Output shape:", pooled.shape)
    print(pooled)

    print("\nOUTPUT DIMENSION EXPERIMENTS")
    print("Input=32, kernel=3, stride=1, padding=0 ->",
          output_size(32, 3, 1, 0))
    print("Input=32, kernel=3, stride=1, padding=1 ->",
          output_size(32, 3, 1, 1))
    print("Input=32, kernel=3, stride=2, padding=1 ->",
          output_size(32, 3, 2, 1))
    print("Input=32, kernel=5, stride=1, padding=0 ->",
          output_size(32, 5, 1, 0))

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    panels = [
        (image, "Input image"),
        (conv_valid, "Conv: p=0, s=1"),
        (conv_same, "Conv: p=1, s=1"),
        (pooled, "Max pool: 2x2, s=2"),
    ]
    for axis, (values, title) in zip(axes, panels):
        axis.imshow(values, cmap="gray")
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle("NumPy Convolution and Max-Pooling")
    fig.tight_layout()
    figure_path = OUTPUT_DIR / "numpy_conv_pool_visualization.png"
    fig.savefig(figure_path, dpi=200)
    plt.show()

    print("\nVisualization saved to:", figure_path)
    print("NumPy convolution and pooling demonstration completed.")


if __name__ == "__main__":
    main()
