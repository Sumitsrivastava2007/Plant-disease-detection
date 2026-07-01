# 🌿 Plant Disease Detection (Advanced)

A Flask web app that uses a **MobileNetV2**-based transfer learning model to detect plant diseases from leaf images. Upload a leaf photo and get the predicted disease along with the model's confidence score.

## ✨ Features

- Transfer learning with MobileNetV2 (pretrained on ImageNet)
- Data augmentation (rotation, zoom, horizontal flip) for better generalization
- Simple Flask web UI for image upload and prediction
- Early stopping + best-model checkpointing during training

## 📁 Project Structure

```
plant_disease_project/
├── app.py                  # Flask web app (loads model, serves predictions)
├── train.py                 # Training script (builds & trains the model)
├── requirements.txt         # Python dependencies
├── models/                  # Trained model + class labels get saved here
├── static/
│   ├── css/style.css
│   └── uploads/             # Uploaded images are stored here
└── templates/
    └── index.html            # Web UI
```

## 🚀 Setup & Usage

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your dataset
Download a plant disease dataset (e.g. [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease)) and arrange it like this:
```
dataset/
├── Class_Name_1/
│   ├── img1.jpg
│   └── ...
├── Class_Name_2/
│   ├── img1.jpg
│   └── ...
```
> The `dataset/` folder is git-ignored — you need to add your own images locally (too large to host on GitHub).

### 5. Train the model
```bash
python train.py
```
This creates `models/plant_model.h5`, `models/class_names.json`, and an `models/accuracy.png` training plot.

### 6. Run the web app
```bash
python app.py
```
Open your browser at **http://127.0.0.1:5000** and upload a leaf image to get a prediction.

## 🧠 Model Details

- **Base model:** MobileNetV2 (frozen, `imagenet` weights)
- **Head:** GlobalAveragePooling → BatchNorm → Dense(128, ReLU) → Dropout(0.5) → Dense(softmax)
- **Input size:** 224x224
- **Loss:** categorical crossentropy | **Optimizer:** Adam

## 📌 Notes

- Trained model files (`*.h5`) and the dataset are excluded from version control via `.gitignore` since they're large binary files. Anyone cloning the repo must train their own model or download weights separately.
- For deployment, consider serving the model behind a production WSGI server (e.g. Gunicorn) instead of Flask's built-in dev server.

## 📄 License

This project is open source — feel free to use and modify it. Add a `LICENSE` file (e.g. MIT) if you plan to share it publicly.
