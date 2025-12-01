"""
data_collector.py - Capture images for trash classification dataset
"""

import cv2
import os
import time
import numpy as np

# ========= CONFIG =========
DATA_DIR = "trash_dataset"  # Main dataset folder
CLASSES = ["paper", "metal", "organic", "plastic"]
IMAGES_PER_CLASS = 200      # Number of images per class
IMAGE_SIZE = (224, 224)     # Resize images to this size
CAM_INDEX = 0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480

# ========= SETUP DIRECTORIES =========
def setup_directories():
    """Create dataset directory structure"""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"✅ Created main dataset directory: {DATA_DIR}")
    
    for class_name in CLASSES:
        class_dir = os.path.join(DATA_DIR, class_name)
        if not os.path.exists(class_dir):
            os.makedirs(class_dir)
            print(f"✅ Created class directory: {class_dir}")
    
    print("\n📁 Directory structure:")
    print(f"{DATA_DIR}/")
    for class_name in CLASSES:
        print(f"  └── {class_name}/")

# ========= CAMERA SETUP =========
def setup_camera():
    """Initialize camera"""
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return None
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    print("✅ Camera initialized successfully")
    return cap

# ========= CAPTURE IMAGES =========
def capture_images_for_class(class_name, cap, images_needed):
    """Capture images for a specific class"""
    class_dir = os.path.join(DATA_DIR, class_name)
    
    # Count existing images
    existing_images = len([f for f in os.listdir(class_dir) if f.endswith('.jpg')])
    start_count = existing_images
    images_to_capture = images_needed - existing_images
    
    if images_to_capture <= 0:
        print(f"✅ {class_name}: Already has {existing_images} images (target: {images_needed})")
        return
    
    print(f"\n🎯 Capturing {images_to_capture} images for '{class_name}'...")
    print("Press:")
    print("  SPACE - Capture image")
    print("  'r'   - Retake last image") 
    print("  's'   - Skip to next class")
    print("  'q'   - Quit completely")
    
    count = start_count
    last_image = None
    last_image_saved = False
    
    while count < images_needed:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break
        
        # Display instructions on frame
        display_frame = frame.copy()
        cv2.putText(display_frame, f"Class: {class_name}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display_frame, f"Progress: {count}/{images_needed}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame, "SPACE=Capture, r=Retake, s=Skip, q=Quit", (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw ROI rectangle (center area)
        h, w = frame.shape[:2]
        roi_size = int(min(h, w) * 0.7)
        x1 = w//2 - roi_size//2
        y1 = h//2 - roi_size//2
        x2 = x1 + roi_size
        y2 = y1 + roi_size
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(display_frame, "Place object here", (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Show last captured image preview
        if last_image is not None and not last_image_saved:
            cv2.putText(display_frame, "LAST CAPTURED - Press 'r' to retake", (10, 140), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        cv2.imshow("Data Collection", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):  # SPACE - Capture image
            # Crop ROI
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                print("❌ ROI is empty, adjust camera")
                continue
            
            # Resize to standard size
            roi_resized = cv2.resize(roi, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            last_image = roi_resized
            last_image_saved = False
            
            # Show preview
            cv2.imshow("Last Captured", roi_resized)
            print(f"📸 Captured image {count+1}, press SPACE to confirm or 'r' to retake")
        
        elif key == ord('r') and last_image is not None:  # Retake
            cv2.destroyWindow("Last Captured")
            last_image = None
            last_image_saved = False
            print("🔄 Retaking last image...")
        
        elif key == ord('s'):  # Skip to next class
            print(f"⏭️ Skipping {class_name}, captured {count} images")
            break
        
        elif key == ord('q'):  # Quit
            print("🛑 Quitting data collection")
            return False
        
        # Confirm and save the image
        if last_image is not None and not last_image_saved and key == ord(' '):
            # Generate filename
            filename = f"{class_name}_{count:04d}.jpg"
            filepath = os.path.join(class_dir, filename)
            
            # Save image
            cv2.imwrite(filepath, last_image)
            print(f"💾 Saved: {filename}")
            
            count += 1
            last_image_saved = True
            cv2.destroyWindow("Last Captured")
    
    print(f"✅ Completed {class_name}: {count} images")
    return True

# ========= DATASET STATISTICS =========
def show_dataset_stats():
    """Show statistics about collected dataset"""
    print("\n📊 DATASET STATISTICS:")
    print("=" * 40)
    total_images = 0
    
    for class_name in CLASSES:
        class_dir = os.path.join(DATA_DIR, class_name)
        if os.path.exists(class_dir):
            images = [f for f in os.listdir(class_dir) if f.endswith('.jpg')]
            print(f"{class_name:>10}: {len(images):>4} images")
            total_images += len(images)
        else:
            print(f"{class_name:>10}: No directory")
    
    print("=" * 40)
    print(f"{'TOTAL':>10}: {total_images:>4} images")
    
    # Show some example images
    if total_images > 0:
        print(f"\n📁 Dataset location: {os.path.abspath(DATA_DIR)}")

# ========= MAIN =========
def main():
    print("🚀 TRASH CLASSIFICATION DATA COLLECTOR")
    print("=" * 50)
    
    # Setup directories
    setup_directories()
    
    # Setup camera
    cap = setup_camera()
    if cap is None:
        return
    
    try:
        # Capture images for each class
        for class_name in CLASSES:
            continue_capture = capture_images_for_class(class_name, cap, IMAGES_PER_CLASS)
            if not continue_capture:
                break
            
            # Small pause between classes
            print("⏳ Switching to next class in 3 seconds...")
            for i in range(3, 0, -1):
                print(f"   {i}...")
                time.sleep(1)
        
        # Show final statistics
        show_dataset_stats()
        
    except KeyboardInterrupt:
        print("\n🛑 Data collection interrupted by user")
    except Exception as e:
        print(f"❌ Error during data collection: {e}")
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("\n👋 Data collection completed!")

if __name__ == "__main__":
    main()