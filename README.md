## Cat_Dog_CNN_Classifier

A deep learning image classification project that identifies whether an image contains a Cat or a Dog. It uses Convolutional Neural Networks (CNN) with TensorFlow/Keras, image preprocessing, data augmentation, model training and evaluation.

## Features

- Image preprocessing: resizing images to 160 × 160 pixels and normalizing pixel values.
- Data augmentation using random horizontal flipping, rotation and zoom.
- CNN architecture with convolutional, max-pooling and dense layers.
- Model training using the Adam optimizer and binary cross-entropy loss.
- Model evaluation using validation accuracy and loss.
- Accuracy and loss curves to visualize training performance.
- Confusion matrix and classification report for model evaluation.
- Trained model saving for future reuse.

## Dataset

**Dataset:** `cats_vs_dogs` from TensorFlow Datasets (TFDS).

| Split | Images |
|---|---:|
| Training | 4,000 |
| Validation | 1,000 |

Labels:
- `0` = Cat
- `1` = Dog

Note: The project uses a selected subset of the dataset for training and validation.

## Project Structure

```text
Cat-Dog-CNN-Classifier/
│
├── Cat_Dog_CNN_Classifier.ipynb
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   └── train.py
│
├── results/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   ├── confusion_matrix_approx.png
│   ├── evaluation_results.txt
│   └── README.md
│
└── screenshots/
```

## Setup and Execution

This project was developed and executed using **Google Colab**.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Kavyakadimella5825/Cat_Dog_CNN_Classifier.git
cd Cat-Dog_CNN_Classifier
```

### Step 2: Open Google Colab

1. Visit [Google Colab](https://colab.research.google.com/).
2. Upload `Cat_Dog_CNN_Classifier.ipynb` or open it from Google Drive.
3. Select **Runtime → Change runtime type**.
4. Choose **T4 GPU** as the hardware accelerator (optional but recommended).

### Step 3: Install Dependencies

Run this command in a Colab code cell if the required packages are not already installed:

```python
!pip install -q tensorflow-datasets importlib-resources
```

### Step 4: Execute the Notebook

Run all notebook cells in sequence using **Runtime → Run all**.

The notebook automatically downloads the Cats vs Dogs dataset using TensorFlow Datasets.

## Requirements

- Python
- Google Colab
- TensorFlow / Keras
- TensorFlow Datasets
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## How It Works

1. **Load Dataset:** Load cat and dog images using TensorFlow Datasets.
2. **Preprocess:** Resize images and normalize pixel values.
3. **Augment:** Apply random flipping, rotation and zoom.
4. **Build CNN:** Create convolutional and pooling layers to learn image features.
5. **Train:** Train the CNN model using the training dataset.
6. **Evaluate:** Measure model performance using validation data.
7. **Visualize:** Generate accuracy curves, loss curves and a confusion matrix.

## Results

### Training Configuration

- Image size: 160 × 160
- Batch size: 32
- Epochs: 3
- Training images: 4,000
- Validation images: 1,000

### Model Performance

| Metric | Result |
|---|---:|
| Training Accuracy | 66.78% |
| Validation Accuracy | 69.60% |
| Validation Loss | 0.5919 |

### Training Performance

- Epoch 1 validation accuracy: 58.10%
- Epoch 2 validation accuracy: 67.80%
- Epoch 3 validation accuracy: 69.60%

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Cat | 0.72 | 0.62 | 0.67 |
| Dog | 0.68 | 0.77 | 0.72 |

## Results Screenshots

The `results/` folder contains:

- Accuracy curve
- Loss curve
- Confusion matrix (approximate)
- Evaluation results

The `screenshots/` folder contains notebook output screenshots, such as sample images, CNN model summary and training results.

## Testing

The project includes:

- Dataset loading and preprocessing checks.
- CNN model creation and compilation.
- Model training and validation.
- Evaluation using accuracy and loss.
- Classification report and confusion matrix visualization.

## Model Saving

The trained model is saved in Keras format for future use.

Example:

```python
model.save("cat_dog_cnn_model.keras")
```

## Limitations

- The model was trained for only 3 epochs.
- Validation accuracy is approximately 69.60%.
- The project uses a subset of the complete dataset.
- More training and hyperparameter tuning may improve performance.
- The validation results are not from an independent test dataset.

## Possible Improvements

- Train with more images.
- Increase the number of epochs.
- Apply transfer learning using MobileNetV2 or VGG16.
- Tune CNN architecture and hyperparameters.
- Add a simple web interface for image predictions.

## Tech Stack

Python, Google Colab, TensorFlow, Keras, TensorFlow Datasets, NumPy, Pandas, Scikit-learn and Matplotlib.

## Author

Kavyakadimella5825
