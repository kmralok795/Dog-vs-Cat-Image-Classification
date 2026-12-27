import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Cats vs Dogs Classifier", page_icon="🐾")
st.title("Cats vs Dogs Classifier")
st.write("Upload a cat or dog image to predict.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("cats_dogs_mobilenetv2.keras")

model = load_model()
class_names = {0: "Cat", 1: "Dog"}

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image_rgb = Image.open(uploaded_file).convert("RGB")
    st.image(image_rgb, caption="Uploaded Image", use_container_width=True)

    resized = image_rgb.resize((224, 224))
    arr = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(arr, axis=0)  # 0-255 RGB (no / 255)

    logits = model.predict(batch, verbose=0)
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
    pred_idx = int(np.argmax(probs))

    st.subheader(f"Prediction: {class_names[pred_idx]}")
    st.write(f"Confidence — Cat: `{probs[0]:.3f}` | Dog: `{probs[1]:.3f}`")