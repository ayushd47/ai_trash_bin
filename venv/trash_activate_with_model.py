"""
trash_activate_working.py - FIXED serial communication
"""

import time
import cv2
import numpy as np
import serial
from serial.tools import list_ports
import tensorflow as tf
import os

# ========= CONFIG =========
MODEL_PATH = "waste_classification_mobilenetv2_pro.keras"
BAUD = 9600  # Try 115200 if this doesn't work
CAM_INDEX = 0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
IMG_SIZE = (224, 224)
CONF_THRESH = 0.65  # Lowered threshold
DEBOUNCE_FRAMES = 3  # Reduced for testing
COOLDOWN_FRAMES = 8

CLASS_NAMES = ["paper", "metal", "organic", "plastic"]
CLASS_TO_CMD = {
    "paper":   "A",
    "metal":   "S", 
    "organic": "D",
    "plastic": "F"
}

# ========= SERIAL FIX =========
def find_and_connect_serial(baud=BAUD):
    """Find and properly connect to Arduino"""
    print("🔍 Scanning for Arduino...")
    
    try:
        ports = list(list_ports.comports())
        if not ports:
            print("❌ No serial ports found!")
            return None
        
        for port in ports:
            print(f"  - {port.device}: {port.description}")
            
            # Try to connect to any available port
            try:
                print(f"🔄 Trying {port.device} at {baud} baud...")
                ser = serial.Serial(
                    port=port.device,
                    baudrate=baud,
                    timeout=1,
                    write_timeout=1,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE
                )
                
                # Wait for Arduino to reset
                time.sleep(2)
                
                # Clear any existing data
                ser.reset_input_buffer()
                ser.reset_output_buffer()
                
                # Test connection
                ser.write(b"TEST\n")
                time.sleep(0.1)
                
                print(f"✅ Connected to {port.device}")
                return ser
                
            except Exception as e:
                print(f"  ❌ Failed to connect to {port.device}: {e}")
                continue
                
    except Exception as e:
        print(f"❌ Serial search error: {e}")
    
    print("⚠️ Running in DEMO mode (no Arduino)")
    return None

def send_to_arduino(ser, command):
    """Send command to Arduino with proper error handling"""
    if ser and ser.is_open:
        try:
            # Clear buffers first
            ser.reset_input_buffer()
            ser.reset_output_buffer()
            
            # Send command
            print(f"📤 SENDING: '{command}'")
            ser.write(command.encode('utf-8'))
            ser.flush()  # Wait until all data is written
            
            # Wait for and read response
            time.sleep(0.1)
            if ser.in_waiting > 0:
                response = ser.readline().decode('utf-8', errors='ignore').strip()
                print(f"📥 ARDUINO RESPONSE: {response}")
            else:
                print("📥 No immediate response from Arduino")
                
            return True
            
        except Exception as e:
            print(f"❌ Serial write failed: {e}")
            return False
    else:
        print(f"📝 [DEMO] Would send: '{command}'")
        return True

# ========= MODEL =========
def load_model():
    """Load model or create dummy"""
    try:
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH)
            print("✅ Model loaded")
            return model
    except:
        pass
    
    # Dummy model
    print("⚠️ Using dummy model")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(4, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    dummy_input = np.random.random((1, 224, 224, 3))
    _ = model.predict(dummy_input, verbose=0)
    return model

# ========= MAIN =========
def main():
    print("🚀 TRASH SEGREGATION - WORKING VERSION")
    print("=" * 50)
    
    # Connect to Arduino FIRST
    ser = find_and_connect_serial()
    
    # Load model
    model = load_model()
    
    # Camera
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("❌ Camera failed")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    print("\n🎮 MANUAL TEST: Press A/S/D/F to test servos directly!")
    print("   If manual works but AI doesn't, it's a model issue")
    print("   If manual doesn't work, it's a serial issue")
    
    # State
    last_cmd = None
    cooldown = 0
    streak_label = None
    streak_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # KEYBOARD CONTROLS (TEST THIS FIRST!)
            key = cv2.waitKey(1) & 0xFF
            manual_cmd = None
            
            if key == 27:  # ESC
                break
            elif key == ord('a'):
                manual_cmd = "A"
            elif key == ord('s'):
                manual_cmd = "S"
            elif key == ord('d'):
                manual_cmd = "D"
            elif key == ord('f'):
                manual_cmd = "F"
            
            # MANUAL COMMAND (TEST THIS!)
            if manual_cmd and cooldown == 0:
                success = send_to_arduino(ser, manual_cmd)
                if success:
                    last_cmd = manual_cmd
                    cooldown = COOLDOWN_FRAMES
                    print(f"✅ MANUAL COMMAND SENT: {manual_cmd}")
            
            # AI PREDICTION (only if manual works)
            if not manual_cmd and cooldown == 0:
                # Preprocess
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(img_rgb, IMG_SIZE)
                img_normalized = img_resized.astype(np.float32) / 255.0
                img_batch = np.expand_dims(img_normalized, axis=0)
                
                # Predict
                preds = model.predict(img_batch, verbose=0)[0]
                idx = np.argmax(preds)
                conf = float(preds[idx])
                label = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else "unknown"
                
                # Display
                status = f"AI: {label} ({conf:.2f}) | Streak: {streak_count}/{DEBOUNCE_FRAMES}"
                cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                
                # Debounce logic
                if conf >= CONF_THRESH:
                    if label == streak_label:
                        streak_count += 1
                    else:
                        streak_label = label
                        streak_count = 1
                    
                    if streak_count >= DEBOUNCE_FRAMES:
                        cmd = CLASS_TO_CMD.get(label, "?")
                        if cmd != last_cmd:
                            success = send_to_arduino(ser, cmd)
                            if success:
                                last_cmd = cmd
                                cooldown = COOLDOWN_FRAMES
                                streak_count = 0
                else:
                    streak_label = None
                    streak_count = 0
            
            # Cooldown
            if cooldown > 0:
                cooldown -= 1
                cv2.putText(frame, f"COOLDOWN: {cooldown}", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            
            cv2.imshow("TrashCam - PRESS A/S/D/F TO TEST", frame)
    
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if ser:
            ser.close()
        print("👋 Done")

if __name__ == "__main__":
    main()