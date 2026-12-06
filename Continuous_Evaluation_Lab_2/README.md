# Deep Learning Lab — Program 2

## Title
**Hugging Face Hub, NumPy Convolution and Max-Pooling, and Basic CNN for CIFAR-10**

## Objectives
1. Explore the Hugging Face Hub and inspect dataset and model cards.
2. Load the CIFAR-10 image dataset from the Hugging Face Hub.
3. Implement 2-D convolution and max-pooling from scratch using NumPy.
4. Investigate the effects of kernel size, stride, and padding.
5. Build and train a basic CNN for CIFAR-10 image classification.

## Files

| File | Purpose |
|---|---|
| `01_huggingface_hub_explorer.py` | Reads Hub metadata and downloads public dataset/model cards. |
| `02_numpy_convolution_pooling.py` | Implements 2-D convolution and max-pooling in NumPy. |
| `03_cifar10_basic_cnn.py` | Loads CIFAR-10 from the Hub and trains a PyTorch CNN. |

## Environment

The project can use the same `.venv-gpu` environment configured for the other lab programs. From the repository root, activate it:

```powershell
.\.venv-gpu\Scripts\Activate.ps1
```

Install the additional packages:

```powershell
python -m pip install -U huggingface_hub datasets matplotlib numpy pillow
```

PyTorch and Torchvision should already be installed in the GPU environment. If setting up a new environment, install the matching PyTorch/Torchvision build from https://pytorch.org/get-started/locally/.

## Run in order

From the repository root:

```powershell
python .\Program_2\01_huggingface_hub_explorer.py
python .\Program_2\02_numpy_convolution_pooling.py
python .\Program_2\03_cifar10_basic_cnn.py
```

The first script only reads public Hub metadata and README cards; it does not require a Hugging Face token and does not upload anything.

The third script loads dataset `uoft-cs/cifar10` from the Hub. It uses the `img` image column and `label` target column. The 50,000-image train split is separated into 90% training and 10% validation; the 10,000-image test split is retained for final testing. The model uses 32x32 RGB images.

## Convolution output-size formula

For one spatial dimension:

```text
output_size = floor((input_size + 2 * padding - kernel_size) / stride) + 1
```

- **Kernel size:** controls the local region inspected by a filter.
- **Stride:** controls how far the filter moves at each step.
- **Padding:** adds border values around the input and can preserve spatial dimensions.

The NumPy script implements single-channel 2-D CNN-style cross-correlation (the kernel is not flipped), which is the convention used by common deep-learning libraries.

## Outputs

Scripts create `Program_2/outputs/` automatically. Expected outputs include:

- `huggingface_hub_exploration.txt`
- `cifar10_dataset_card.md`
- `example_model_card.md`
- `numpy_conv_pool_visualization.png`
- `cifar10_basic_cnn_best.pth`
- `cifar10_training_results.csv`
- `cifar10_training_curves.png`
- `model_card.md` for the trained CIFAR-10 CNN

The CIFAR-10 cache is managed by Hugging Face Datasets and should not be committed to Git.

## Git ignore

Add this line to the repository's root `.gitignore`:

```text
Program_2/data/
```

Do not commit downloaded datasets, virtual environments, or large model checkpoint files unless your instructor specifically asks for them. Keep result CSVs, plots, source files, and model cards for the lab record.
