from flask import Flask, render_template, request, Response, jsonify
import os
import cv2
import numpy as np
import tensorflow as tf
from werkzeug.utils import secure_filename
import time

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
model = tf.keras.models.load_model("plant_disease_model.h5")

# Define classes
CLASS_LABELS = {
    "Apple": ["Apple Black Rot", "Apple Cedar Rust", "Apple Healthy"],
    "Banana": ["Banana Healthy","Banana Cordana", "Banana Pestalotiopsis"],
    "Grape": ["Grape Black Rot", "Grape Esca", "Grape Healthy"],
    "Potato": ["Potato Early Blight", "Potato Late Blight", "Potato Healthy"],
    "Tomato": ["Tomato Bacterial Spot", "Tomato Early Blight", "Tomato Healthy"]
}

IMG_SIZE = 224
selected_leaf_type = "Banana"

# Preprocess
def preprocess_image(image):
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = np.expand_dims(image, axis=0)
    image = image / 255.0
    return image

# Get prediction
def get_prediction(image, leaf_type):
    all_labels = sum(CLASS_LABELS.values(), [])
    leaf_labels = CLASS_LABELS[leaf_type]
    preds = model.predict(preprocess_image(image))[0]
    idx_start = all_labels.index(leaf_labels[0])
    idx_end = idx_start + len(leaf_labels)
    class_preds = preds[idx_start:idx_end]
    max_idx = np.argmax(class_preds)
    confidence = class_preds[max_idx]
    return leaf_labels[max_idx], confidence

# Home page
@app.route("/", methods=["GET", "POST"])
def index():
    global selected_leaf_type
    result = None
    filename = None

    if request.method == "POST":
        selected_leaf_type = request.form.get("leaf_type", "Banana")

        if 'file' in request.files:
            file = request.files["file"]
            if file and file.filename != "":
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(filepath)
                image = cv2.imread(filepath)
                result = get_prediction(image, selected_leaf_type)

    return render_template("index.html", uploaded_image=filename, result=result, selected_leaf_type=selected_leaf_type)

# Set leaf type via API
@app.route("/set_leaf_type", methods=["POST"])
def set_leaf_type():
    global selected_leaf_type
    selected_leaf_type = request.json.get("leaf_type", "Banana")
    return jsonify(success=True)

# Webcam live prediction
def generate_frames():
    global selected_leaf_type
    cap = cv2.VideoCapture(0)
    last_pred_time = 0
    result_text = ""

    while True:
        success, frame = cap.read()
        if not success:
            break

        current_time = time.time()
        if current_time - last_pred_time > 5:
            pred_class, conf = get_prediction(frame, selected_leaf_type)
            if conf >= 0.75:
                result_text = f"{pred_class} ({conf*100:.2f}%)"
            else:
                result_text = "Try another photo"
            last_pred_time = current_time

        display = frame.copy()
        cv2.putText(display, result_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (10, 200, 10), 2)
        ret, buffer = cv2.imencode('.jpg', display)
        frame = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()
    cv2.destroyAllWindows()

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

# Start Flask app
if __name__ == "__main__":
    app.run(debug=False)
