"""
test_model.py - Test the trained trash classification model
"""

import tensorflow as tf
import cv2
import numpy as np
import os

# Load your trained model
model = tf.keras.models.load_model("trash_classifier.h5")

CLASS_NAMES = ["paper", "metal", "organic", "plastic"]
IMG_SIZE = (224, 224)

def predict_image(image_path):
    """Predict class for a single image"""
    # Load and preprocess image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    
    # Predict
    predictions = model.predict(img)[0]
    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    confidence = np.max(predictions)
    
    print(f"📸 Image: {os.path.basename(image_path)}")
    print(f"🎯 Prediction: {predicted_class} (confidence: {confidence:.2f})")
    print("📊 All probabilities:")
    for i, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_name}: {predictions[i]:.3f}")
    print("-" * 40)
    
    return predicted_class, confidence

def test_with_camera():
    """Test model with webcam in real-time"""
    cap = cv2.VideoCapture(0)
    
    print("🎥 Starting camera test...")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Preprocess frame
        display_frame = frame.copy()
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        
        # Predict
        predictions = model.predict(img, verbose=0)[0]
        predicted_class = CLASS_NAMES[np.argmax(predictions)]
        confidence = np.max(predictions)
        
        # Display results
        cv2.putText(display_frame, f"Pred: {predicted_class}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display_frame, f"Conf: {confidence:.2f}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("Model Test", display_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Test with sample images from your dataset
    print("🧪 Testing trained model...")
    
    # Test a few sample images from each class
    for class_name in CLASS_NAMES:
        class_dir = os.path.join("trash_dataset", class_name)
        if os.path.exists(class_dir):
            images = [f for f in os.listdir(class_dir) if f.endswith('.jpg')][:2]  # Test 2 images per class
            for img_file in images:
                img_path = os.path.join(class_dir, img_file)
                predict_image(img_path)
    
    # Test with camera
    test_with_camera()