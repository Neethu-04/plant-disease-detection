import tensorflow as tf
import numpy as np
import cv2
import os
from tensorflow.keras.preprocessing import image

# Load the trained model
MODEL_PATH = "plant_disease_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Define image size and class labels
IMG_SIZE = 224  # MobileNetV2 input size
CLASS_LABELS = ['Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
                'Banana_cordana', 'Banana_pestalotiopsis', 'Banana__healthy',
                'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___healthy',
                'Potato___Early_blight', 'Potato___healthy', 'Potato___Late_blight',
                'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___healthy']

def predict_disease(img_path):
    # Load image
    img = cv2.imread(img_path)
    if img is None:
        print("Error: Could not read image. Check file path.")
        return
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0  # Normalize
    img = np.expand_dims(img, axis=0)

    # Make prediction
    predictions = model.predict(img)
    predicted_class = np.argmax(predictions)
    confidence = np.max(predictions)

    print(f"Predicted Disease: {CLASS_LABELS[predicted_class]} with confidence {confidence:.2f}")

if __name__ == "__main__":
    img_path = "test_image.jpg"  # Replace with actual image path
    predict_disease(img_path)