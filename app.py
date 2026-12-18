import os

# The model was saved with Keras 2 (HDF5 format). Newer TensorFlow versions ship Keras 3,
# which can't load it, so use the Keras 2 package (tf_keras) instead.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import cv2
import numpy as np
import tensorflow as tf

from flask import Flask, request, render_template, jsonify, send_from_directory
from werkzeug.utils import secure_filename

# ----------------------------------------------------------------------------
# 1. Initialize Flask
# ----------------------------------------------------------------------------
app = Flask(__name__)

# Make sure this directory structure exists on your machine:
#   your_project/
#       app.py
#       best_cnn_model.keras
#       templates/
#           index.html
#       static/
#           style.css
#           images/
#               potato.jpg
#               pepperbell.jpg
#               tomato.jpg
#
# The 'static' folder will contain CSS, JS, and image files.

# ----------------------------------------------------------------------------
# 2. Load your model and define parameters
# ----------------------------------------------------------------------------

MODEL_PATH = 'best_cnn_model.keras'  # Custom CNN trained in notebook/plant4.ipynb
model = tf.keras.models.load_model(MODEL_PATH)

# If the order matches your 'disease_types' from your training script:
disease_types = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy',
    'Potato___Early_blight', 'Potato___healthy', 'Potato___Late_blight',
    'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_healthy',
    'Tomato_Late_blight', 'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite', 'Tomato__Target_Spot',
    'Tomato__Tomato_mosaic_virus', 'Tomato__Tomato_YellowLeaf__Curl_Virus'
]
# If your training script discovered them in a different order, adjust them here:
# disease_types = [...]

IMAGE_SIZE = 128  # Must match the training input size (plant4.ipynb uses 128x128)
N_CHANNELS = 3

# ----------------------------------------------------------------------------
# 3. Define the HSV segmentation function
# ----------------------------------------------------------------------------
def segment_leaf_hsv(image_bgr):
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    
    lower_green = np.array([25, 40, 40], dtype=np.uint8)
    upper_green = np.array([85, 255, 255], dtype=np.uint8)
    
    mask = cv2.inRange(hsv, lower_green, upper_green)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.erode(mask, kernel, iterations=2)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return image_bgr
    
    max_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(max_contour)
    
    cropped = image_bgr[y:y+h, x:x+w]
    max_side = max(w, h)
    square = np.zeros((max_side, max_side, 3), dtype=np.uint8)
    
    x_offset = (max_side - w) // 2
    y_offset = (max_side - h) // 2
    square[y_offset:y_offset+h, x_offset:x_offset+w] = cropped
    return square

# ----------------------------------------------------------------------------
# 4. Routes
# ----------------------------------------------------------------------------

@app.route('/')
def index():
    # This renders your templates/index.html
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # 1) Check if the file is in the request
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    # 2) Read file as cv2 image (BGR)
    filename = secure_filename(file.filename)
    file_bytes = np.frombuffer(file.read(), np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        return jsonify({"error": "Could not decode image"}), 400
    
    # 3) Segment + resize
    seg = segment_leaf_hsv(image_bgr)
    seg_resized = cv2.resize(seg, (IMAGE_SIZE, IMAGE_SIZE))
    seg_float = seg_resized.astype('float32') / 255.0
    seg_float = np.expand_dims(seg_float, axis=0)  # shape (1,256,256,3)
    
    # 4) Predict
    preds = model.predict(seg_float)
    class_idx = np.argmax(preds, axis=1)[0]
    predicted_label = disease_types[class_idx]
    
    # 5) Return JSON
    return jsonify({"prediction": predicted_label})

# Optionally, serve static files if needed
# But by default, Flask will serve them from /static when you use url_for('static', ...)

# ----------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------
if __name__ == '__main__':
    # Debug mode for local testing; use host='0.0.0.0' if deploying
    app.run(debug=True, port=int(os.environ.get("PORT", 5000)))