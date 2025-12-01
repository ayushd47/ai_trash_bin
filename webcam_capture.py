import streamlit as st
import cv2
import time
import os
import numpy as np

# Function to get available cameras
def get_available_cameras():
    available_cameras = []
    for i in range(10):  # Check up to 10 cameras
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available_cameras.append(i)
            cap.release()
    return available_cameras

st.title("Webcam Capture with Streamlit")

# Create a directory for images
if not os.path.exists("captured_images"):
    os.makedirs("captured_images")

available_cameras = get_available_cameras()

if not available_cameras:
    st.error("No webcams found.")
else:
    camera_index = st.selectbox("Select a webcam", available_cameras)

    if 'capturing' not in st.session_state:
        st.session_state.capturing = False

    start_button = st.button("Start Capture")
    stop_button = st.button("Stop Capture")

    if start_button:
        st.session_state.capturing = True

    if stop_button:
        st.session_state.capturing = False

    if st.session_state.capturing:
        st.info(f"Capturing from webcam {camera_index}. Images are saved every 10 seconds.")
        
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            st.error("Cannot open selected webcam.")
        else:
            image_placeholder = st.empty()
            
            while st.session_state.capturing:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Failed to grab frame from webcam.")
                    break

                # Convert the frame to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image_placeholder.image(frame_rgb, channels="RGB")

                # Save image every 10 seconds
                img_name = f"captured_images/capture_{time.strftime('%Y%m%d-%H%M%S')}.png"
                cv2.imwrite(img_name, frame)
                st.write(f"Image saved: {img_name}")
                
                # Wait for 10 seconds
                time.sleep(10)

            cap.release()
            st.success("Capture stopped.")