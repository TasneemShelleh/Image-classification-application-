import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import tensorflow_hub as hub
import tensorflow_datasets as tfds
import json
import argparse
from pathlib import Path
import sys

#  python predict.py ./test_images/hard-leaved_pocket_orchid.jpg ./my_flower_model.h5 --top_k 5


def parse_args():
    parser = argparse.ArgumentParser(description='Predict flower name from an image using a trained model.')
    
    # Required positional arguments
    parser.add_argument('image_path', type=str, help='Path to the image file')
    parser.add_argument('model_path', type=str, help='Path to the trained model file')
    
    # Optional arguments
    parser.add_argument('--top_k', type=int, default=5, help='Return top K most likely classes')
    parser.add_argument('--category_names', type=str, default='label_map.json', help='Path to a JSON file mapping labels to category names')
    
    return parser.parse_args()


def validate_paths(args):
    missing_files = []

    image = Path(args.image_path)
    model = Path(args.model_path)
    category = Path(args.category_names)

    if not image.is_file():
        missing_files.append(f"Image file not found: {image}")
    if not model.is_file():
        missing_files.append(f"Model file not found: {model}")
    if not category.is_file():
        missing_files.append(f"Category names file not found: {category}")

    if missing_files:
        for msg in missing_files:
            print(f"Error: {msg}", file=sys.stderr)
        sys.exit(1)

args = parse_args()
validate_paths(args)

# Load the Keras model

loaded_model = tf.keras.models.load_model(
    # 'my_flower_model.h5',
    args.model_path,
    custom_objects={'KerasLayer': hub.KerasLayer}
)

with open(args.category_names, 'r') as f:
    class_names = json.load(f)

# Create the process_image function

def process_image(image):
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, (224, 224))
    image /= 255
    return image.numpy()


# Plot the original image alongside the image produced by the process_image function
from PIL import Image

# image_path = './test_images/hard-leaved_pocket_orchid.jpg'
image_path = args.image_path
im = Image.open(image_path)
test_image = np.asarray(im)

processed_test_image = process_image(test_image)

fig, (ax1, ax2) = plt.subplots(figsize=(10,10), ncols=2)
ax1.imshow(test_image)
ax1.set_title('Original Image')
ax2.imshow(processed_test_image)
ax2.set_title('Processed Image')
plt.tight_layout()
plt.show()


# Create the predict function
def predict(image_path, model, top_k=args.top_k):
    img = Image.open(image_path)
    img_array = np.asarray(img)
    processed_img = process_image(img_array)
    img_batch = np.expand_dims(processed_img, axis=0) 
    predictions = model.predict(img_batch)
    top_k_probs, top_k_indices = tf.math.top_k(predictions[0], k=top_k)
    top_k_probs = top_k_probs.numpy()
    top_k_classes = [str(i) for i in top_k_indices.numpy()]
    return top_k_probs, top_k_classes


# Plot the input image along with the top 5 classes
def view_prediction(image_path, model, top_k=5):
    probs, classes = predict(image_path, model, top_k=top_k)
    flower_names = [class_names[c] for c in classes]
    image = Image.open(image_path)
    fig, (ax1, ax2) = plt.subplots(figsize=(6, 9), ncols=2)
    ax1.imshow(image)
    ax1.axis('off')
    
    y_pos = np.arange(len(flower_names))
    ax2.barh(y_pos, probs)
    ax2.set_aspect(0.1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(flower_names)
    ax2.invert_yaxis()  # highest prob on top
    ax2.set_xlim(0, 1.1)
    ax2.set_title('Class Probability')

    plt.tight_layout()
    plt.show()

    
# view_prediction('./test_images/hard-leaved_pocket_orchid.jpg', loaded_model)
view_prediction(args.image_path, loaded_model)

