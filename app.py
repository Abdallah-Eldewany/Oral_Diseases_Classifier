import json
import os
import shutil
import tempfile
import urllib.request

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

# The 6 classes in the same order the notebook got them (alphabetical folder names).
class_names = ["calculus", "caries", "discoloration", "gingivitis", "hypodontia", "ulcer"]

# The two settings that must match training exactly, or the predictions are wrong.
MODEL_FILE = "resnet50_oral.keras"
IMAGE_SIZE = (224, 224)

# The trained model is about 200 MB, so it is not stored in this repository.
# It is attached to this repository's releases, and the repository is private,
# so the app downloads it with a read-only GitHub token kept in the Streamlit secrets
# (Settings -> Secrets, as GITHUB_TOKEN = "...").
REPO = "Abdallah-Eldewany/Oral_Diseases_Classifier"
RELEASE_TAG = "v1.0"

st.title("Oral Diseases Classifier")
st.write("Upload a photo of the mouth or teeth and the model predicts one of the 6 diseases.")


def github_token():
    # Streamlit secrets first, then an environment variable, so both local and cloud runs work.
    try:
        token = st.secrets.get("GITHUB_TOKEN")
    except Exception:
        token = None
    return token or os.environ.get("GITHUB_TOKEN")


def asset_id(token):
    # Ask the release which asset holds the model, so the link does not have to be hard-coded.
    url = f"https://api.github.com/repos/{REPO}/releases/tags/{RELEASE_TAG}"
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)
    for asset in release.get("assets", []):
        if asset.get("name") == MODEL_FILE:
            return asset["id"]
    raise RuntimeError(f"{MODEL_FILE} is not attached to release {RELEASE_TAG}.")


# Load the model once and keep it in memory, instead of reloading it on every click.
@st.cache_resource
def load_model(filename):
    # The file next to app.py is used if it is there; otherwise it is downloaded once per session.
    path = filename if os.path.exists(filename) else os.path.join(tempfile.gettempdir(), filename)
    if not os.path.exists(path):
        token = github_token()
        if not token:
            st.error(
                "The model download needs a GitHub token. Add GITHUB_TOKEN to this app's "
                "secrets (Settings -> Secrets) and reboot the app."
            )
            st.stop()
        with st.spinner("Downloading the model (about 200 MB). This happens once per session."):
            url = f"https://api.github.com/repos/{REPO}/releases/assets/{asset_id(token)}"
            request = urllib.request.Request(
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/octet-stream",
                    "X-GitHub-Api-Version": "2022-11-28",
                },
            )
            with urllib.request.urlopen(request, timeout=600) as response, open(path, "wb") as f:
                shutil.copyfileobj(response, f)
    return tf.keras.models.load_model(path)


model = load_model(MODEL_FILE)
uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    # Show the image the user picked.
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image")

    # Resize to 224x224 and scale the pixels the same way the notebook did for ResNet50.
    x = np.array(image.resize(IMAGE_SIZE, Image.BILINEAR), dtype="float32")[None, ...]
    x = preprocess_input(x)

    # One probability per class.
    probs = model.predict(x, verbose=0)[0]

    # The winning class and how sure the model is, as a percentage.
    best = int(np.argmax(probs))
    st.subheader(f"Prediction: {class_names[best]}")
    st.write(f"Confidence: {probs[best] * 100:.1f}%")

    # Every class as a bar, so it is clear what else the model considered.
    st.bar_chart({name: float(p) for name, p in zip(class_names, probs)})
