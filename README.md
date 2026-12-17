## Cat_Dog_CNN_Classifier
A deep learning image classifier that identifies whether an input image contains a Cat or a Dog. It uses a Convolutional Neural Network (CNN) built with TensorFlow and Keras. The project includes image preprocessing, data augmentation, model training, evaluation using accuracy and classification metrics, and saving the trained model for reuse.
## Features
Dataset loading using TensorFlow Datasets (`cats_vs_dogs`)
Image resizing to 160 × 160 pixels
Pixel normalization to the range 0–1
Data augmentation using horizontal flipping, rotation and zoom
CNN model with Conv2D, MaxPooling2D, Flatten, Dense and Dropout layers
Model training using the Adam optimizer and binary cross-entropy loss
Evaluation using accuracy, confusion matrix and classification report
Training accuracy and loss visualizations
Trained model saved in Keras format (`.keras`)
## Dataset
The project uses the Cats vs Dogs dataset provided by TensorFlow Datasets (`cats_vs_dogs`).
The notebook creates the following split from the dataset's training split:
Split	Portion
Training	80%
Validation	20%
Labels:
`0` = Cat
`1` = Dog
The notebook uses a smaller subset for the demonstrated training and evaluation run:
Purpose	Images
Training subset	4,000
Validation/evaluation subset	1,000
Note: TensorFlow Datasets reported that 1,738 corrupted images were skipped while preparing the dataset.
## Project structure
```text
Cat_Dog_CNN_Classifier/
│
├── results/
│   └── results/
│       ├── README.md
│       ├── accuracy_curve.png
│       ├── confusion_matrix_approx.png
│       ├── evaluation_results.txt
│       └── loss_curve.png
│
├── screenshots/
│   ├── 01_sample_cat_dog_images.png
│   ├── 02_cnn_model_summary.png
│   ├── 03_model_fitting_output.png
│   ├── 04_accuracy_curve.png
│   ├── 05_loss_curve.png
│   ├── 06_confusion_matrix.png
│   ├── 07_evaluation_results.png
│   └── 08_classification_report.png
│
├── src/
│   └── train.py
│
├── .gitignore
├── Cat_Dog_CNN_Classifier.ipynb
├── README.md
└── requirements.txt
```
## Setup
Open the notebook in Google Colab or Jupyter Notebook.
Install the required packages:
```bash
pip install tensorflow tensorflow-datasets importlib-resources scikit-learn numpy matplotlib
```
Run the notebook cells in order. The first run downloads and prepares the Cats vs Dogs dataset, so an internet connection is required.
## How it works
Load dataset: Load the Cats vs Dogs image dataset using TensorFlow Datasets.
Preprocess images: Resize each image to 160 × 160 pixels and normalize pixel values by dividing by 255.
Augment data: Apply random horizontal flipping, rotation and zoom to introduce image variations during training.
Build CNN: Use convolution and max-pooling layers to learn visual features, followed by dense layers for classification.
Train model: Train the CNN using the Adam optimizer and binary cross-entropy loss.
Evaluate: Measure accuracy and loss, and generate a confusion matrix and classification report.
Save model: Save the trained model as `cat_dog_cnn_model.keras`.
## Model architecture
The CNN contains:
Input layer: accepts images of shape `160 × 160 × 3`
Data augmentation: random horizontal flip, rotation and zoom
Convolutional layers: 32, 64 and 128 filters with ReLU activation
Max pooling layers: reduce the spatial dimensions of feature maps
Flatten layer: converts feature maps into a one-dimensional vector
Dense layer: 128 neurons with ReLU activation
Dropout layer: dropout rate of 0.4 to help reduce overfitting
Output layer: 1 neuron with sigmoid activation for binary classification
The model has 5,401,921 total parameters.
## Training configuration
Setting	Value
Image size	160 × 160
Batch size	32
Training subset	4,000 images
Validation subset	1,000 images
Epochs	3
Optimizer	Adam
Loss function	Binary cross-entropy
Output activation	Sigmoid
## Results
The saved notebook run produced the following results on the 1,000-image validation/evaluation subset:
Metric	Result
Evaluation accuracy	69.60%
Evaluation loss	0.5919
Weighted F1-score	0.69
## Classification report
Class	Precision	Recall	F1-score	Support
Cat	0.72	0.62	0.67	489
Dog	0.68	0.77	0.72	511
Overall accuracy	—	—	0.70	1,000
The notebook also displays training/validation accuracy, training/validation loss and a confusion matrix.
## Result screenshots
The screenshots below are from the uploaded notebook run. They are stored in the `screenshots/` folder.
## Sample cat and dog images
![Sample cat and dog images](screenshots/01_sample_cat_dog_images.png)
## CNN model summary
![CNN model summary](screenshots/02_cnn_model_summary.png)
## Model fitting output
![Model fitting output](screenshots/03_model_fitting_output.png)
## Accuracy curve
![Training and validation accuracy](screenshots/04_accuracy_curve.png)
## Loss curve
![Training and validation loss](screenshots/05_loss_curve.png)
## Confusion matrix
![Confusion matrix](screenshots/06_confusion_matrix.png)
## Evaluation results
![Evaluation results](screenshots/07_evaluation_results.png)
## Classification report
![Classification report](screenshots/08_classification_report.png)
The recorded final epoch reached 66.78% training accuracy and 69.60% validation accuracy. Evaluation on the 1,000-image validation subset reported 69.60% accuracy and 0.5919 loss. These are the saved notebook results; a future rerun may produce different values. The validation subset is not a separate independent test set.
## Testing
The notebook evaluates the trained model on the selected 1,000-image validation subset. It generates predicted labels and compares them with the actual labels using:
Accuracy and evaluation loss
## Confusion matrix
Precision, recall and F1-score for each class
Using the saved model
The notebook saves the trained model with:
```python
model.save("cat_dog_cnn_model.keras")
```
Load it later using TensorFlow/Keras:
```python
import tensorflow as tf

model = tf.keras.models.load_model("cat_dog_cnn_model.keras")
```
For prediction, an image must be resized to `160 × 160`, converted to a numerical array, and normalized to the range 0–1 in the same way as the training images. The sigmoid output is a score: values above `0.5` indicate Dog (label `1`), while values at or below `0.5` indicate Cat (label `0`).
## Limitations
The demonstrated training run uses only 4,000 training images and 1,000 validation images rather than the full dataset.
The model is trained for 3 epochs, so additional training and tuning may improve performance.
The reported accuracy is based on the selected validation subset and is not an independent test-set result.
Predictions may be less reliable for blurry, unusually sized, poorly lit or unfamiliar images.
The notebook trains and saves the model; it does not currently include a Gradio or other web interface.
## Possible improvements
Train on a larger portion of the dataset and for more epochs.
Add an independent test split for final evaluation.
Tune learning rate, batch size and model architecture.
Compare the CNN with transfer-learning models such as MobileNet or VGG.
Add a simple web interface for uploading an image and displaying the predicted class.
Save sample prediction screenshots and additional evaluation visualizations.
## Tech stack
Python, TensorFlow, Keras, TensorFlow Datasets, NumPy, Matplotlib, scikit-learn, Jupyter Notebook / Google Colab.
## Author
Kavyakadimella5825
