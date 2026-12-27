# Dog-vs-Cat-Image-Classification

# Cats vs Dogs Classifier (MobileNetV2 + Streamlit)

## Project Description

This project is an end-to-end binary image classification web application that identifies whether an uploaded image is a **Cat** or a **Dog**. The model is built on `MobileNetV2`, trained in Google Colab, exported in `.keras` format, and served through an interactive Streamlit interface (`app.py`) where users can upload an image and view the predicted class along with confidence scores.

## Project Structure

Dog vs Cat Classification/
├── app.py
├── requirements.txt
├── cats_dogs_mobilenetv2.keras
├── .gitignore
└── README.md

## Model & Preprocessing

- Model: MobileNetV2 fine-tuned for binary classification (0 = Cat, 1 = Dog).
- Input format: 224x224 RGB images in the 0-255 range (no manual / 255 scaling, since preprocessing is handled within the model/inference pipeline).

## Run Locally

python -m pip install -r requirements.txt
python -m streamlit run app.py

## Deploy on Streamlit Community Cloud

1. Push app.py, requirements.txt, README.md, and cats_dogs_mobilenetv2.keras to a GitHub repository (use Git LFS or external hosting if the .keras file exceeds GitHub's size limit).
2. Connect the repository and branch on Streamlit Community Cloud with app.py as the main file.
