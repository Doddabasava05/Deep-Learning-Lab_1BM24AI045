---
library_name: pytorch
pipeline_tag: image-classification
datasets:
  - uoft-cs/cifar10
tags:
  - cifar10
  - convolutional-neural-network
---

# Basic CNN for CIFAR-10

## Model description

A compact convolutional neural network implemented in PyTorch for ten-class
image classification on CIFAR-10. The model contains convolution, batch
normalization, ReLU, max-pooling, dropout, and fully connected layers.

## Intended use

Educational demonstration for a Deep Learning Lab assignment. It is intended
for classifying images from the CIFAR-10 benchmark, not for safety-critical use.

## Dataset

Dataset repository: [uoft-cs/cifar10](https://huggingface.co/datasets/uoft-cs/cifar10)

The experiment uses the dataset's training split, with 10% reserved for
validation, and the official test split for final evaluation.

## Training procedure

- Framework: PyTorch
- Device used: cpu
- Batch size: 128
- Epochs configured: 10
- Learning rate: 0.001
- Best validation epoch: 10
- Test accuracy: 81.87%

## Labels

airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## Limitations

This is a compact educational baseline. Results depend on the training
configuration, random seed, runtime environment, and dataset version.
