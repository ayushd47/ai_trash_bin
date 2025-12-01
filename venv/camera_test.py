import cv2

def list_available_cameras(max_index=5):
    """Scan connected cameras and list available indices."""
    print("Scanning available cameras...")
    available = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            print(f"✅ Camera found at index {i}")
            available.append(i)
            cap.release()
        else:
            print(f"❌ No camera at index {i}")
    if not available:
        raise RuntimeError("No cameras detected! Check your connection.")
    return available

def open_camera(index):
    """Open selected camera using best available backend."""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            print(f"🎥 Opened camera {index} with backend {backend}")
            return cap
        cap.release()
    raise RuntimeError(f"Camera {index} not available with any backend")

# --- Optional: reduce OpenCV console spam ---
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

# --- MAIN PROGRAM ---
available = list_available_cameras(4)
chosen = available[0]
if len(available) > 1:
    chosen = int(input(f"Enter camera index to use {available}: "))

cap = open_camera(chosen)
print("Press ESC to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame not received. Check camera connection.")
        break
    cv2.imshow("External Webcam View", frame)

    # ESC key to exit
    if (cv2.waitKey(1) & 0xFF) == 27:
        break

cap.release()
cv2.destroyAllWindows()
