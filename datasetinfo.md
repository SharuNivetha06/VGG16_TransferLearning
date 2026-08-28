# Dataset Info: CIFAR-10

## Source
The notebook uses the built-in CIFAR-10 loader from Keras:
```python
tf.keras.datasets.cifar10.load_data()
```
No manual download is required — the dataset is fetched automatically on first use
and cached locally (typically under `~/.keras/datasets/cifar-10-batches-py/`).

## Overview
CIFAR-10 is a labeled image dataset of small natural images, commonly used as a
benchmark for image classification.

- **Total images:** 60,000
- **Image size:** 32 x 32 pixels, RGB (3 channels)
- **Classes (10):** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- **Original split:** 50,000 training images, 10,000 test images
- **Class balance:** Evenly distributed — 6,000 images per class overall

## Split used in this notebook
The original 50,000-image training set is further split into training and
validation subsets, using an explicit random seed and stratified sampling to
preserve class balance:

| Split | Size | Source |
|-------|------|--------|
| Train | 45,000 (90%) | `train_test_split` on the original training set, `stratify=y_train_full`, `random_state=42` |
| Validation | 5,000 (10%) | Same split as above |
| Test | 10,000 | Original CIFAR-10 test set (untouched) |

## Preprocessing applied
- **Normalization:** Pixel values scaled from `[0, 255]` to `[0.0, 1.0]` by dividing
  by 255.
- **Label encoding:** Integer class labels one-hot encoded into 10-dimensional
  vectors via `to_categorical`.
- **Resizing (model input only):** For the VGG16 and ResNet50 transfer-learning
  models, a `Resizing` layer upsamples the 32x32 images to 96x96 inside the model
  graph (both networks expect larger inputs than CIFAR-10's native resolution),
  followed by the architecture-specific `preprocess_input` function
  (`vgg16.preprocess_input` / `resnet50.preprocess_input`).
- The from-scratch architectures (LeNet-5, AlexNet-style, mini-GoogLeNet) consume
  the native 32x32 resolution directly.

## Class labels
```python
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
```
CIFAR-10 was collected by Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton
(University of Toronto). It's freely available for research use; see the
official page for citation details: https://www.cs.toronto.edu/~kriz/cifar.html
