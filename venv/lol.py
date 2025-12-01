# lol.py
import os
# === 1. KILL ALL SPAM BEFORE ANYTHING ELSE ===
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'        # 3 = ERROR only (hides WARNING+INFO)
os.environ['OPENCV_LOG_LEVEL'] = 'FATAL'       # Kills ALL OpenCV logs
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'

import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import time
from datetime import datetime
from PIL import Image

# === 2. LOAD MODEL (silently) ===
@st.cache_resource
def load_model():
    tf.keras.backend.clear_session()
    model = tf.keras.models.load_model(
        "waste_classification_mobilenetv2_pro.keras",
        compile=False,
    )
    model.compile(optimizer="adam", loss="categorical_crossentropy")
    return model

model = load_model()

# === 3. SETTINGS ===
CLASS_NAMES = ["metal waste", "organic waste", "paper waste", "plastic waste"]
IMG_PATH = "img1.jpg"
INTERVAL = 10

# === 4. PREDICTION – ONLY prints what you want ===
def get_waste_class(img_path):
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0).astype(np.float32)
    pred = model.predict(arr, verbose=0)[0]
    idx = np.argmax(pred)
    confidence = pred[idx] * 100
    waste_class = CLASS_NAMES[idx]
    print(f"{waste_class} – {confidence:.2f}%")
    return waste_class, confidence

# === 5. UI – NO DEPRECATION WARNINGS ===
st.set_page_config(page_title="Waste Snap", layout="centered")
st.title("Waste Snap – Every 10 sec")

# === 6. CAMERA DETECTION – NO SPAM, NO ERRORS ===
cams = {}
for i in range(10):
    try:
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(i)  # fallback
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                cams[f"Camera {i}"] = i
            cap.release()
    except:
        pass  # silently ignore broken indices

if not cams:
    st.error("No camera found! Check Windows privacy settings → Camera access.")
    st.stop()

cam_name = st.selectbox("Select camera:", list(cams.keys()), key="cam_select")
cam_id = cams[cam_name]

# Placeholders
count_ph = st.empty()
image_ph = st.empty()
result_ph = st.empty()
preview_ph = st.empty()

# === 7. START BUTTON ===
if st.button("Start Capture", type="primary"):
    cap = None
    for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
        cap = cv2.VideoCapture(cam_id, backend)
        if cap.isOpened():
            break
    if not cap or not cap.isOpened():
        st.error("Failed to open camera!")
        st.stop()

    st.success(f"Using **{cam_name}** – snapping every {INTERVAL}s")
    last_snap = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            st.error("Camera disconnected!")
            break

        # Live preview
        preview_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        preview_ph.image(preview_rgb, channels="RGB", width="stretch")

        elapsed = time.time() - last_snap
        countdown = max(0, INTERVAL - int(elapsed))
        count_ph.markdown(f"**Next snap in:** {countdown} sec")

        if elapsed >= INTERVAL:
            cv2.imwrite(IMG_PATH, frame)
            last_snap = time.time()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_ph.image(rgb, caption=f"Captured – {datetime.now():%H:%M:%S}", width="stretch")

            waste_class, confidence = get_waste_class(IMG_PATH)
            result_ph.success(f"**Waste:** {waste_class} – **Confidence:** {confidence:.2f}%")

        time.sleep(0.05)

    cap.release()