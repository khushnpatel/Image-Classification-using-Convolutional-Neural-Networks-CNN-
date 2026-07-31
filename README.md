# Assignment 9 — Cats vs Dogs Classification using CNN

**Name:** Khush N Patel
**Registration No:** 23BEC10013

## Objective
Build and evaluate a Convolutional Neural Network (CNN) that classifies pet images into **Cats** and **Dogs**, to support an animal welfare organization in automating pet image classification.

## Dataset Link
[Dog and Cat Classification Dataset — Kaggle](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)

> The dataset is **not** included in this repository (per submission guidelines). The full Kaggle dataset contains ~25,000 real photographs (12,500 cats + 12,500 dogs). Since this notebook was run on a single-CPU machine, a stratified random subsample of **3,000 images (1,500 cats + 1,500 dogs)** was used so the entire pipeline could be trained and evaluated end-to-end with real outputs. The code is unchanged for the full dataset — only re-point `DATA_DIR` to the full Kaggle folders.

## Libraries Used
- TensorFlow / Keras (model building, training, `ImageDataGenerator`)
- NumPy, Pandas
- Matplotlib, Seaborn (visualization)
- scikit-learn (precision, recall, F1-score, confusion matrix)
- Pillow (image loading for sample display)

## Methodology
1. **Data Understanding** — Loaded the dataset folder structure (`cats/`, `dogs/`), displayed 5 sample images with labels, and reported class count, image dimensions, and total image count.
2. **Data Preprocessing** — Resized all images to 128×128, normalized pixel values to [0, 1], split the data 80% train / 20% test with a fixed random seed, and created `ImageDataGenerator.flow_from_directory` generators.
3. **Model Development** — Built a 3-block CNN (Conv2D + MaxPooling2D ×3), followed by Flatten → Dense(128, ReLU) → Dense(1, Sigmoid). Compiled with Adam optimizer and binary crossentropy loss, trained for 10 epochs.
4. **Model Evaluation** — Computed test accuracy, precision, recall, F1-score, confusion matrix, and plotted accuracy/loss vs. epoch curves.

## CNN Architecture
| Layer | Output | Details |
|---|---|---|
| Conv2D | 32 filters | 3×3 kernel, ReLU |
| MaxPooling2D | — | 2×2 |
| Conv2D | 64 filters | 3×3 kernel, ReLU |
| MaxPooling2D | — | 2×2 |
| Conv2D | 128 filters | 3×3 kernel, ReLU |
| MaxPooling2D | — | 2×2 |
| Flatten | — | — |
| Dense | 128 units | ReLU |
| Dense (Output) | 1 unit | Sigmoid |

**Optimizer:** Adam | **Loss:** Binary Crossentropy | **Metric:** Accuracy | **Epochs:** 10

## Results

| Metric | Value |
|---|---|
| Test Accuracy | 73.17% |
| Precision | 72.35% |
| Recall | 75.00% |
| F1-Score | 73.65% |

**Confusion Matrix, Accuracy vs Epoch, and Loss vs Epoch plots** are included in the notebook (and saved as `confusion_matrix.png` / `accuracy_loss_curves.png`).

### Observations
1. Training accuracy rose steadily across epochs while validation accuracy improved more slowly and fluctuated — an early sign of overfitting on the smaller 3,000-image training subsample.
2. Training loss decreased fairly consistently, but validation loss began climbing again in the final epochs, reinforcing the overfitting signal.
3. Misclassifications in the confusion matrix were fairly balanced between cats-as-dogs and dogs-as-cats, suggesting errors stem from visually ambiguous images rather than class imbalance (the dataset was balanced 50/50).
4. Precision and recall were close to each other, indicating the model isn't strongly biased toward either class at the default 0.5 sigmoid threshold.

## Conclusion
This assignment implemented a Convolutional Neural Network to classify images of cats and dogs, using a stratified 3,000-image subsample of the Kaggle Dog and Cat Classification dataset (resized to 128×128, normalized, split 80/20). The convolution and pooling blocks progressively extracted low-level features (edges, textures) in early layers and higher-level shape/pattern features (ears, fur texture, facial structure) in deeper layers, while pooling reduced spatial dimensions, computational cost, and gave translation invariance. Compared to a plain ANN, which would flatten raw pixels and lose spatial relationships, the CNN's convolutional filters exploit image structure directly, learning more efficiently with fewer parameters and generalizing better. A key limitation is that CNNs still need large, diverse datasets to generalize well — with only 3,000 images and no augmentation, the model showed early overfitting; performance would likely improve with more data, augmentation, dropout, or transfer learning.

## Files
- `Assignment-9.ipynb` — full notebook with code, outputs, and visualizations
- `sample_images.png`, `confusion_matrix.png`, `accuracy_loss_curves.png` — exported plots
- `README.md` — this file
