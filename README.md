# Brain Tumor MRI Classification (CNN)

A convolutional neural network built from scratch with TensorFlow/Keras to classify brain MRI scans into four categories: **glioma, meningioma, pituitary tumor, no tumor**.

## Project Overview

Manual MRI review by radiologists is accurate but time-consuming. This project explores whether a CNN trained from scratch (no transfer learning) can assist in flagging tumor type from an MRI image.

Pipeline covered:
- Exploratory data analysis
- Data preprocessing & augmentation
- CNN architecture design
- Training with callbacks (early stopping, LR scheduling, checkpointing)
- Evaluation (accuracy, confusion matrix, classification report)
- Sample predictions on held-out test images

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar (Kaggle) — ~7,000 MRI images across 4 classes.

## Tech Stack

Python · TensorFlow/Keras · NumPy · OpenCV · Matplotlib · Seaborn · scikit-learn

## Model Architecture

4 convolutional blocks (Conv2D → BatchNorm → MaxPooling, filters 32→64→128→256), followed by Global Average Pooling and two dense layers (256, 128) with dropout, ending in a 4-way softmax.

## How to Run

1. Clone this repo:
   ```bash
   git clone https://github.com/<your-username>/brain_tumor_classification.git
   cd brain_tumor_classification
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download the dataset from the Kaggle link above and place it locally (see the "Dataset Setup" note inside the notebook for the exact folder structure expected).
4. Open `brain_tumor_classification.ipynb` in Jupyter Notebook, JupyterLab, or upload it to Google Colab/Kaggle and run all cells.

## Results

- Final Test Accuracy: **0.7506%**
- Validation Accuracy: **0.8509%**


- Successfully classified MRI images into four categories:
  - Glioma
  - Meningioma
  - Pituitary Tumor
  - No Tumor

The confusion matrix and training curves are shown below.
## Confusion Matrix

![Confusion Matrix](Result_Images/confusion_matrix.png)

## Accuracy Curve

![Accuracy Curve](Result_Images/accuracy_curve.png)

## Loss Curve

![Loss Curve](Result_Images/loss_curve.png)

## Notes

- The model is trained and validated on a proper train/validation split from the Training set; the Testing set is held out and only used for final evaluation.
- This is an educational/portfolio project, not a diagnostic tool. It is not intended for clinical use.

## License

MIT
