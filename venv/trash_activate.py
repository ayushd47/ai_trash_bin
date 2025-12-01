"""
trash_activate.py - DEBUG VERSION
"""

import time
import cv2
import numpy as np
import serial
from serial.tools import list_ports

# ========= CONFIG =========
MODEL_PATH = "model.h5"          
WEIGHTS_PATH = "model.weights.h5"  
BAUD = 9600
CAM_INDEX = 0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
IMG_SIZE = (224, 224)
CONF_THRESH = 0.60  # LOWERED threshold for testing
DEBOUNCE_FRAMES = 3  # REDUCED for testing
COOLDOWN_FRAMES = 8

CLASS_NAMES = ["paper", "metal", "organic", "plastic"]
CLASS_TO_CMD = {
    "paper":   "A",
    "metal":   "S", 
    "organic": "D",
    "plastic": "F"
}

# ========= MODEL LOADING =========
def build_model():
    """Simple CNN model for trash classification"""
    import tensorflow as tf
    from tensorflow.keras import layers, models
    
    model = tf.keras.Sequential([
        layers.Input(shape=(224, 224, 3)),
        layers.Rescaling(1./255),
        layers.Conv2D(32, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu'), 
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation='relu'),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dense(4, activation='softmax')
    ])
    return model

def load_classifier():
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    
    print("🔍 Looking for model files...")
    
    # Try full model first
    try:
        model = load_model(MODEL_PATH)
        print("✅ Loaded full model successfully!")
        return model
    except Exception as e:
        print(f"❌ Full model load failed: {e}")
    
    # Try weights
    try:
        model = build_model()
        model.load_weights(WEIGHTS_PATH)
        print("✅ Loaded weights successfully!")
        return model
    except Exception as e:
        print(f"❌ Weights load failed: {e}")
    
    # If no model files, create a dummy model for testing
    print("⚠️ No model files found. Using DUMMY model for testing.")
    model = build_model()
    dummy_input = np.random.random((1, 224, 224, 3))
    _ = model.predict(dummy_input, verbose=0)
    print("✅ Dummy model ready for testing")
    return model

# ========= SERIAL =========
def find_serial_port(baud=BAUD):
    """Find and connect to Arduino"""
    try:
        ports = list(list_ports.comports())
        print("🔍 Scanning serial ports:")
        
        for p in ports:
            print(f"  - {p.device}: {p.description}")
            if 'Arduino' in p.description or 'CH340' in p.description or 'USB' in p.description:
                try:
                    ser = serial.Serial(p.device, baud, timeout=1)
                    time.sleep(2)
                    print(f"✅ Connected to Arduino on {p.device}")
                    return ser
                except Exception as e:
                    print(f"  ❌ Failed: {e}")
        
        # If no Arduino found, try all ports
        for p in ports:
            try:
                ser = serial.Serial(p.device, baud, timeout=1)
                time.sleep(2)
                print(f"✅ Connected on {p.device}")
                return ser
            except Exception as e:
                print(f"  ❌ Failed: {e}")
                
    except Exception as e:
        print(f"❌ Serial port search error: {e}")
    
    print("⚠️ No Arduino found. Running in DEMO mode.")
    return None

# ========= CAMERA =========
def open_camera(index=0):
    """Open camera with fallback"""
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        print("✅ Camera opened")
        return cap
    else:
        print("❌ Cannot open camera")
        return None

# ========= PRE/POST PROCESS =========
def preprocess_frame(frame_bgr):
    """Crop and preprocess frame for model"""
    if frame_bgr is None:
        return None, (0, 0, 0, 0)
    
    h, w = frame_bgr.shape[:2]
    box_size = int(min(h, w) * 0.6)
    y1 = max(0, h//2 - box_size//2)
    x1 = max(0, w//2 - box_size//2)
    y2 = min(h, y1 + box_size)
    x2 = min(w, x1 + box_size)
    
    roi = frame_bgr[y1:y2, x1:x2]
    
    if roi.size == 0:
        return None, (x1, y1, box_size, box_size)
    
    img = cv2.resize(roi, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img, (x1, y1, box_size, box_size)

def predict_class(model, frame_bgr):
    """Run model prediction"""
    if frame_bgr is None:
        return "none", 0.0, (0, 0, 0, 0), []
    
    img, roi_box = preprocess_frame(frame_bgr)
    if img is None:
        return "none", 0.0, roi_box, []
    
    try:
        preds = model.predict(img, verbose=0)[0]
        idx = np.argmax(preds)
        conf = float(preds[idx])
        label = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else "unknown"
        return label, conf, roi_box, preds
    except Exception as e:
        return "error", 0.0, roi_box, []

# ========= DEBUG PREDICTION =========
def debug_prediction(label, conf, probs, streak_count):
    """Print detailed prediction info"""
    print(f"🎯 {label.upper()}: {conf:.3f} | Streak: {streak_count} | All: ", end="")
    for i, cls in enumerate(CLASS_NAMES):
        if i < len(probs):
            print(f"{cls}={probs[i]:.3f} ", end="")
    print()

# ========= MAIN LOOP =========
def main():
    print("🚀 Starting Trash Classification System - DEBUG MODE...")
    
    # Load model
    model = load_classifier()
    
    # Connect to Arduino
    ser = find_serial_port()
    
    # Open camera
    cap = open_camera(CAM_INDEX)
    if not cap:
        print("❌ No camera available")
        return
    
    print("\n🎮 Controls:")
    print("  A/S/D/F - Manual override")
    print("  ESC - Quit")
    print("  R - Reset streak counter")
    print("\n🔍 Look at the console for detection info...")
    
    # State variables
    last_cmd = None
    cooldown = 0
    streak_label = None
    streak_count = 0
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Bad frame")
                break
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            manual_cmd = None
            
            if key == 27:  # ESC
                break
            elif key == ord('r') or key == ord('R'):  # Reset streak
                streak_count = 0
                streak_label = None
                print("🔄 Streak reset")
            elif key in (ord('a'), ord('A')):
                manual_cmd = "A"
            elif key in (ord('s'), ord('S')):  
                manual_cmd = "S"
            elif key in (ord('d'), ord('D')):
                manual_cmd = "D"
            elif key in (ord('f'), ord('F')):
                manual_cmd = "F"
            
            # Process manual command
            if manual_cmd:
                if ser:
                    ser.write(manual_cmd.encode('utf-8'))
                    ser.flush()
                print(f"🎮 [MANUAL] Sent -> {manual_cmd}")
                last_cmd = manual_cmd
                cooldown = COOLDOWN_FRAMES
                streak_count = 0  # Reset AI streak
            
            # Run AI prediction
            label, conf, roi_box, probs = predict_class(model, frame)
            frame_count += 1
            
            # Draw UI
            x, y, w, h = roi_box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Color code based on confidence
            color = (0, 255, 0) if conf >= CONF_THRESH else (0, 165, 255)  # Green or Orange
            
            # Status text
            status = f"AI: {label} ({conf:.2f}) | Streak: {streak_count}/{DEBOUNCE_FRAMES}"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Confidence bar
            bar_width = 200
            bar_height = 20
            conf_width = int(conf * bar_width)
            cv2.rectangle(frame, (10, 50), (10 + bar_width, 50 + bar_height), (50, 50, 50), -1)
            cv2.rectangle(frame, (10, 50), (10 + conf_width, 50 + bar_height), color, -1)
            cv2.putText(frame, f"Confidence: {conf:.2f}", (15, 65), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Threshold line
            thresh_x = 10 + int(CONF_THRESH * bar_width)
            cv2.line(frame, (thresh_x, 50), (thresh_x, 50 + bar_height), (255, 255, 255), 2)
            
            # Cooldown indicator
            if cooldown > 0:
                cd_text = f"COOLDOWN: {cooldown}"
                cv2.putText(frame, cd_text, (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Print prediction details (more frequently)
            if frame_count % 10 == 0 and len(probs) > 0:
                debug_prediction(label, conf, probs, streak_count)
            
            # Debounce logic
            if conf >= CONF_THRESH:
                if label == streak_label:
                    streak_count += 1
                else:
                    streak_label = label
                    streak_count = 1
                    print(f"🔄 New streak: {label} (conf: {conf:.3f})")
                
                # Send command if consistent and not in cooldown
                if streak_count >= DEBOUNCE_FRAMES and cooldown == 0:
                    cmd = CLASS_TO_CMD.get(label, "?")
                    if cmd != last_cmd:
                        if ser:
                            try:
                                ser.write(cmd.encode('utf-8'))
                                ser.flush()
                                print(f"🤖 [AI-TRIGGERED] Sent -> {cmd} ({label}, conf={conf:.2f}, streak={streak_count})")
                                print(">>> SERVO SHOULD MOVE NOW! <<<")
                            except Exception as e:
                                print(f"❌ Serial write failed: {e}")
                        else:
                            print(f"🤖 [DEMO] Would send -> {cmd} ({label}, conf={conf:.2f})")
                        
                        last_cmd = cmd
                        cooldown = COOLDOWN_FRAMES
                        streak_count = 0  # Reset after sending
            else:
                # Reset streak if confidence too low
                if streak_count > 0:
                    print(f"📉 Confidence too low: {conf:.3f} < {CONF_THRESH}, resetting streak")
                    streak_label = None
                    streak_count = 0
            
            # Cooldown counter
            if cooldown > 0:
                cooldown -= 1
            
            # Read Arduino responses
            if ser:
                try:
                    if ser.in_waiting > 0:
                        response = ser.readline().decode('utf-8', errors='ignore').strip()
                        if response:
                            print(f"📟 Arduino: {response}")
                except Exception as e:
                    print(f"❌ Serial read error: {e}")
            
            # Display frame
            cv2.imshow("TrashCam AI - DEBUG MODE", frame)
    
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if ser:
            ser.close()
        print("👋 System shutdown complete")

if __name__ == "__main__":
    main()