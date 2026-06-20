# Image Classification Application

This project is an image classification application that predicts the type of flower shown in an input image. The model was trained using deep learning and transfer learning with TensorFlow, TensorFlow Hub, and the Oxford Flowers 102 dataset.

The application allows the user to pass an image path and a trained model file, then returns the top predicted flower classes with their probabilities.

## Project Overview

The goal of this project is to build an AI application that can classify flower images into one of 102 flower categories. The project includes model training, image preprocessing, model saving, and command-line prediction.

The trained model uses a pre-trained MobileNet feature extractor from TensorFlow Hub, followed by a custom classification layer for the 102 flower classes.

## Repository Files

```text
Image-classification-application/
│
├── Project_Image_Classifier_Project.ipynb   # Notebook for training and testing the model
├── predict.py                               # Command-line prediction script
├── label_map.json                           # Maps class labels to flower names
├── my_flower_model.h5                       # Saved trained Keras model
└── README.md                                # Project documentation
```

## Dataset

The project uses the Oxford Flowers 102 dataset, which contains images of 102 different flower categories.

The dataset is loaded using TensorFlow Datasets. Each image is resized and normalized before being passed to the model.

Image preprocessing includes:

* Resizing images to `224 x 224`
* Converting images to `float32`
* Normalizing pixel values to the range `[0, 1]`

## Model Architecture

The model is built using transfer learning.

The main components are:

* MobileNetV2 feature extractor from TensorFlow Hub
* Dense output layer with 102 neurons
* Softmax activation for multi-class classification

The MobileNetV2 layer is used as a fixed feature extractor, while the final dense layer is trained to classify the flower images.

## Technologies Used

* Python
* TensorFlow
* TensorFlow Hub
* TensorFlow Datasets
* NumPy
* Matplotlib
* Pillow
* JSON
* argparse

## Installation

Install the required libraries before running the project:

```bash
pip install tensorflow tensorflow-hub tensorflow-datasets numpy matplotlib pillow
```

## How to Run the Prediction Script

Use the following command format:

```bash
python predict.py <image_path> <model_path> --top_k <number_of_predictions> --category_names <label_map_path>
```

Example:

```bash
python predict.py ./test_images/hard-leaved_pocket_orchid.jpg ./my_flower_model.h5 --top_k 5 --category_names label_map.json
```

If `--top_k` is not provided, the default value is `5`.

If `--category_names` is not provided, the script uses:

```text
label_map.json
```

## Example Command

```bash
python predict.py ./test_images/hard-leaved_pocket_orchid.jpg ./my_flower_model.h5 --top_k 5
```

This command will:

1. Load the input image
2. Preprocess the image
3. Load the trained model
4. Predict the most likely flower classes
5. Display the original and processed image
6. Show the top predictions in a bar chart

## Main Functions

### `process_image(image)`

Preprocesses the input image before prediction.

It performs:

* Image resizing to `224 x 224`
* Pixel normalization
* Conversion to NumPy format

### `predict(image_path, model, top_k)`

Predicts the top K most likely flower classes for the input image.

It returns:

* Top K probabilities
* Top K predicted class labels

### `view_prediction(image_path, model, top_k)`

Displays the input image with a horizontal bar chart showing the top predicted flower classes and their probabilities.

## Output

The application displays:

* The original image
* The processed image
* The predicted flower names
* The probability of each predicted class

## Project Workflow

```text
Input Image
    ↓
Image Preprocessing
    ↓
Load Trained Model
    ↓
Model Prediction
    ↓
Top K Classes
    ↓
Flower Name Mapping
    ↓
Prediction Visualization
```

## Notes

* The model file `my_flower_model.h5` must be available in the project folder.
* The file `label_map.json` is required to convert class numbers into flower names.
* The input image path must be valid.
* The model expects images with size `224 x 224`.

## Authors

* Tasneem Shelleh
