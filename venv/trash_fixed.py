"""
trash_manual_test.py - MANUAL TRASH TYPE SELECTION
"""

import time
import cv2
import numpy as np
import serial
from serial.tools import list_ports

# ========= CONFIG =========
BAUD = 9600
CAM_INDEX = 0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480

CLASS_NAMES = ["paper", "metal", "organic", "plastic"]
CLASS_TO_CMD = {
    "paper":   "A",
    "metal":   "S", 
    "organic": "D",
    "plastic": "F"
}

# ========= SERIAL =========
def find_arduino():
    """Find and connect to Arduino"""
    print("🔍 Scanning for Arduino...")
    try:
        ports = list_ports.comports()
        for port in ports:
            print(f"  - {port.device}: {port.description}")
            try:
                ser = serial.Serial(port.device, BAUD, timeout=1)
                time.sleep(2)  # Wait for reset
                print(f"✅ Connected to {port.device}")
                return ser
            except:
                continue
    except Exception as e:
        print(f"❌ Serial error: {e}")
    return None

def send_command(ser, cmd):
    """Send command to Arduino"""
    if ser and ser.is_open:
        try:
            print(f"📤 SENDING: '{cmd}'")
            ser.write(cmd.encode())
            ser.flush()
            time.sleep(0.1)
            
            # Read response
            if ser.in_waiting > 0:
                response = ser.readline().decode('utf-8', errors='ignore').strip()
                print(f"📥 ARDUINO: {response}")
            return True
        except Exception as e:
            print(f"❌ Serial error: {e}")
    else:
        print(f"📝 [DEMO] Would send: '{cmd}'")
    return False

# ========= MAIN =========
def main():
    print("🚀 MANUAL TRASH SEGREGATION TEST")
    print("=" * 50)
    
    # Connect to Arduino FIRST
    ser = find_arduino()
    
    # Camera
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("❌ Camera failed")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    print("\n🎮 MANUAL TRASH TYPE SELECTION:")
    print("  1 - PAPER (A)")
    print("  2 - METAL (S)")  
    print("  3 - PLASTIC (F)")
    print("  4 - ORGANIC (D)")
    print("  ESC - Quit")
    print("\n📝 Instructions:")
    print("  - Add PAPER to camera -> Press 1")
    print("  - Add METAL to camera -> Press 2")
    print("  - Add PLASTIC to camera -> Press 3")
    print("  - Add ORGANIC to camera -> Press 4")
    print("  - Servos should move for each type!")
    
    current_trash_type = "None"
    cooldown = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # KEYBOARD CONTROLS
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                break
            
            # MANUAL TRASH TYPE SELECTION
            trash_cmd = None
            if key == ord('1'):
                trash_cmd = "A"
                current_trash_type = "PAPER"
            elif key == ord('2'):
                trash_cmd = "S"
                current_trash_type = "METAL"  
            elif key == ord('3'):
                trash_cmd = "F"
                current_trash_type = "PLASTIC"
            elif key == ord('4'):
                trash_cmd = "D"
                current_trash_type = "ORGANIC"
            
            # Process trash type command
            if trash_cmd and cooldown == 0:
                success = send_command(ser, trash_cmd)
                if success:
                    print(f"✅ TRASH TYPE SET: {current_trash_type}")
                    cooldown = 20  # 20 frame cooldown
            
            # Cooldown
            if cooldown > 0:
                cooldown -= 1
            
            # Display current status
            status = f"Current: {current_trash_type}"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display instructions on screen
            instructions = [
                "1=PAPER, 2=METAL, 3=PLASTIC, 4=ORGANIC",
                "ESC=Quit",
                f"Cooldown: {cooldown}"
            ]
            
            for i, instruction in enumerate(instructions):
                cv2.putText(frame, instruction, (10, 60 + i*25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Draw ROI area
            h, w = frame.shape[:2]
            roi_size = int(min(h, w) * 0.6)
            x1 = w//2 - roi_size//2
            y1 = h//2 - roi_size//2
            x2 = x1 + roi_size
            y2 = y1 + roi_size
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Place trash here", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            cv2.imshow("MANUAL TRASH TEST - Press 1/2/3/4", frame)
    
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if ser:
            ser.close()
        print("👋 Manual testing completed!")

if __name__ == "__main__":
    main()