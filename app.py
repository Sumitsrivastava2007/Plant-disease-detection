
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import json, os
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

model = tf.keras.models.load_model("models/plant_model.h5")

with open("models/class_names.json") as f:
    class_names = json.load(f)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def predict(img_path):
    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)
    idx = np.argmax(pred)
    confidence = float(np.max(pred))

    label = class_names[idx].replace("___"," ").title()
    return label, confidence

@app.route("/", methods=["GET","POST"])
def index():
    prediction=None
    confidence=None
    img_path=None

    if request.method=="POST":
        file = request.files['file']
        if file:
            path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(path)
            prediction, confidence = predict(path)
            img_path = path

    return render_template("index.html", prediction=prediction, confidence=confidence, img_path=img_path)

if __name__ == "__main__":
    app.run(debug=True)
