
# Pneumonia Detection from Chest X-rays

This project investigates binary classification of chest X-ray images using a pretrained DenseNet121 model. The objective is to distinguish between NORMAL and PNEUMONIA radiographs.

The pretrained feature extractor is frozen, and only the final classification layer is trained.

The notebook includes:
- Baseline training with Binary Cross-Entropy.
- Model evaluation using classification metrics and confusion matrices.
- Classification threshold analysis.
- A second experiment using a weighted loss function.
- Comparison between the baseline and weighted models.

## Dataset

The [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset is downloaded automatically using `kagglehub`.

The original training dataset is split into 85% training and 15% validation, using stratified sampling. The original test dataset is kept separate.

| Dataset | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Training | 1140 | 3293 | 4433 |
| Validation | 201 | 582 | 783 |
| Testing | 234 | 390 | 624 |

The original validation subset containing 16 images is not used.

## Requirements

The experiment was developed in Google Colab using Python and GPU acceleration.

Main libraries:
- PyTorch and Torchvision
- NumPy
- scikit-learn
- Matplotlib
- Pillow
- KaggleHub

If `kagglehub` is not installed, run:

```python
%pip install kagglehub
```

## Running the Experiment

The notebook can be opened in Google Colab using either of the following methods.

### Option 1: Open from GitHub

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File > Open notebook > GitHub**.
3. Enter the repository URL: https://github.com/FicaBogdan15/Pneumonia_detection
4. Select `Pneumonia_detection.ipynb`.

### Option 2: Download and Upload the Notebook

1. Open the [GitHub repository](https://github.com/FicaBogdan15/Pneumonia_detection).
2. Download `Pneumonia_detection.ipynb` to your computer.
3. Open [Google Colab](https://colab.research.google.com/).
4. Select **File > Upload notebook**.
5. Choose the downloaded `.ipynb` file.

### Execution

After opening the notebook:

1. Select **Runtime > Change runtime type** and enable a GPU.
2. Install any missing dependencies.
3. Choose whether to train the models from scratch or load existing checkpoints.
4. Run the notebook cells sequentially, from top to bottom.

The notebook automatically downloads and prepares the dataset.

### Training from Scratch

If no checkpoints are present in `/content/Pneumonia_DL/`, the notebook trains both models.

The training configuration is:

| Parameter | Value |
|---|---|
| Architecture | DenseNet121 |
| Pretrained weights | ImageNet |
| Trainable parameters | 1025 |
| Epochs | 30 |
| Batch size | 32 |
| Optimizer | SGD |
| Learning rate | 0.01 |
| Random seed | 42 |

The baseline uses `BCEWithLogitsLoss`. The second experiment uses the same architecture and training configuration, with `pos_weight = 1140 / 3293` applied to the training loss.

For both experiments, the best checkpoint is selected using the lowest validation loss. Standard BCE is used during validation.

### Loading Previously Trained Models

The trained models and training histories are available in the [GitHub Release v1.0](https://github.com/FicaBogdan15/Pneumonia_detection/releases/tag/v1.0).

To evaluate the saved models without repeating training:

1. Open the release linked above.
2. Download `Pneumonia_DL.zip` from the Assets section.
3. Open the notebook in Google Colab.
4. Upload the ZIP archive to `/content/`.
5. Extract its contents into `/content/Pneumonia_DL/` before running the training cells.

To extract the archive, run:

```python
!mkdir -p /content/Pneumonia_DL
!unzip -o /content/Pneumonia_DL.zip -d /content/Pneumonia_DL
```

The folder should contain:

```text
/content/Pneumonia_DL/
├── densenet121_baseline.pth
├── training_history.json
├── densenet121_weighted.pth
└── training_history_weighted.json
```

The `.pth` files contain the saved model parameters, while the `.json` files contain the training histories.

When the checkpoints and their complete histories are available, the notebook skips the corresponding training stages and proceeds with evaluation.

Files stored in `/content/` are temporary and must be uploaded again after resetting the Colab runtime.

## Experimental Results

The following results were obtained on the independent test set containing 624 images.

| Metric | Baseline | Weighted BCE |
|---|---:|---:|
| Accuracy | 79.81% | 81.25% |
| Recall | 99.23% | 98.97% |
| Specificity | 47.44% | 51.71% |
| Balanced Accuracy | 73.33% | 75.34% |
| Precision | 75.88% | 77.35% |
| F1-score | 86.00% | 86.84% |
| ROC-AUC | 0.9583 | 0.9559 |
| False Positives | 123 | 113 |
| False Negatives | 3 | 4 |

Both models were evaluated using a classification threshold of 0.50.

### Classification Threshold Analysis

The baseline model was also evaluated using different classification thresholds.

A threshold of 0.41 was selected using the validation set, by maximizing balanced accuracy while maintaining recall of at least 98%.

On the test set, this threshold reduced false negatives from 3 to 2, but increased false positives from 123 to 135.

## Reproducibility

The notebook uses a fixed random seed of 42 for Python, NumPy, and PyTorch.

Results from a new training run may vary slightly depending on the GPU and software environment.

The saved checkpoints provided in [Release v1.0](https://github.com/FicaBogdan15/Pneumonia_detection/releases/tag/v1.0) can be used to reproduce the reported evaluation results without retraining.

## Limitations

The dataset originates from a single pediatric medical center. Patient-level independence between training and validation could not be verified, and each model configuration was trained only once.
