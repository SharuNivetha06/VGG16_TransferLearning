# Transfer Learning on CIFAR-10 (VGG16) + Architecture Comparison

This notebook trains an image classifier on CIFAR-10 using **transfer learning with VGG16**
(pretrained on ImageNet), then benchmarks it against several CNN architectures
(LeNet-5, AlexNet, a mini GoogLeNet, and ResNet50) trained on the same data.

## What the notebook does

1. **Data loading & preprocessing** — Loads CIFAR-10, creates a stratified 90/10
   train/validation split from the training set, normalizes pixel values to `[0, 1]`,
   and one-hot encodes the 10 class labels.
2. **Sample visualization** — Plots a 2x5 grid of sample training images with their
   class labels (`sample_images.png`).
3. **VGG16 transfer learning model** — Builds a model that resizes 32x32 inputs to
   96x96, applies VGG16 preprocessing, and passes them through a frozen VGG16 backbone
   (`include_top=False`), followed by global average pooling, a 256-unit dense layer,
   dropout (0.3), and a 10-way softmax head.
4. **Two-stage training**:
   - **Stage 1 (feature extraction):** VGG16 backbone frozen, trained for 10 epochs
     at `lr=1e-3`.
   - **Stage 2 (fine-tuning):** Last 4 layers of the backbone unfrozen, trained for
     6 more epochs at a lower `lr=1e-5`.
5. **Training curves** — Plots accuracy and loss vs. epoch across both stages, with a
   dashed line marking where fine-tuning begins (`accuracy_plot.png`, `loss_plot.png`).
6. **Evaluation** — Computes test accuracy, macro precision/recall/F1, a full
   classification report, and a confusion matrix heatmap (`confusion_matrix.png`).
7. **Architecture comparison** — Trains four more models from a common CIFAR-10 split
   for 10 epochs each and compares test accuracy, parameter count, and training time:
   - LeNet-5 (from scratch)
   - AlexNet-style CNN (from scratch)
   - A scaled-down GoogLeNet with Inception modules (from scratch)
   - ResNet50 (transfer learning, same frozen-backbone approach as VGG16)

## Notebook structure (cell-by-cell)

| Cell | Purpose |
|------|---------|
| 1 | Imports |
| 2 | Load CIFAR-10, split, normalize, one-hot encode |
| 3 | Plot sample images |
| 4 | Build VGG16 transfer-learning model |
| 5 | Stage 1 training (frozen backbone) |
| 6 | Stage 2 training (fine-tuning) |
| 7 | Plot accuracy/loss curves |
| 8 | Final evaluation + confusion matrix |
| 9 | Build & train LeNet-5, AlexNet, mini-GoogLeNet, ResNet50 for comparison |

## Outputs

Running the notebook produces these files in the working directory:
- `sample_images.png` — sample CIFAR-10 images grid
- `accuracy_plot.png` — training/validation accuracy over both training stages
- `loss_plot.png` — training/validation loss over both training stages
- `confusion_matrix.png` — VGG16 model confusion matrix on the test set

## Notes

- A fixed random seed (`42`) is set for `tensorflow` and `numpy` for reproducibility;
  exact results can still vary slightly by hardware/backend.
- A GPU is strongly recommended — training 5 CNNs (2 of them with ImageNet backbones)
  is slow on CPU.
- See `DatasetInfo.md` for details on CIFAR-10 and `requirements.txt` for the exact
  package list.
