"""
train_model.py - Train trash classification model from collected images
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2

# ========= CONFIG =========
DATA_DIR = "trash_dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
MODEL_SAVE_PATH = "trash_classifier.h5"

CLASS_NAMES = ["paper", "metal", "organic", "plastic"]
NUM_CLASSES = len(CLASS_NAMES)

# ========= DATA PREPARATION =========
def load_and_prepare_data():
    """Load images and labels from dataset directory"""
    print("📁 Loading dataset...")
    
    images = []
    labels = []
    
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(DATA_DIR, class_name)
        
        if not os.path.exists(class_dir):
            print(f"❌ Warning: {class_dir} not found")
            continue
            
        image_files = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        print(f"📊 {class_name}: {len(image_files)} images")
        
        for img_file in image_files:
            img_path = os.path.join(class_dir, img_file)
            
            # Load and preprocess image
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, IMG_SIZE)
                img = img.astype(np.float32) / 255.0  # Normalize to [0,1]
                
                images.append(img)
                labels.append(class_idx)
    
    images = np.array(images)
    labels = np.array(labels)
    
    print(f"✅ Loaded {len(images)} total images")
    return images, labels

# ========= DATA AUGMENTATION =========
def create_data_generators(images, labels):
    """Create data generators with augmentation"""
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        images, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"📊 Training samples: {len(X_train)}")
    print(f"📊 Validation samples: {len(X_val)}")
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest'
    )
    
    # No augmentation for validation
    val_datagen = ImageDataGenerator()
    
    train_generator = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)
    val_generator = val_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE)
    
    return train_generator, val_generator, X_train, X_val, y_train, y_val

# ========= MODEL ARCHITECTURE =========
def create_model():
    """Create CNN model for trash classification"""
    
    # Option 1: Simple CNN (good for starting)
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        
        # First Conv Block
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Conv Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Conv Block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Fourth Conv Block
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Classifier
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model

def create_transfer_learning_model():
    """Create model using Transfer Learning (more accurate)"""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model

# ========= TRAINING =========
def train_model():
    """Main training function"""
    print("🚀 Starting model training...")
    
    # Load data
    images, labels = load_and_prepare_data()
    
    if len(images) == 0:
        print("❌ No images found! Please check your dataset directory.")
        return
    
    # Create data generators
    train_gen, val_gen, X_train, X_val, y_train, y_val = create_data_generators(images, labels)
    
    # Create model
    print("🛠️ Creating model...")
    
    # Choose model type:
    # model = create_model()  # Simple CNN
    model = create_transfer_learning_model()  # Transfer Learning (recommended)
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("📋 Model summary:")
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5),
        keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH,
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        )
    ]
    
    # Train model
    print("🎯 Starting training...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save(MODEL_SAVE_PATH)
    print(f"✅ Model saved as: {MODEL_SAVE_PATH}")
    
    return history, model

# ========= EVALUATION =========
def plot_training_history(history):
    """Plot training history"""
    plt.figure(figsize=(12, 4))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

def evaluate_model(model, images, labels):
    """Evaluate model performance"""
    from sklearn.metrics import classification_report, confusion_matrix
    import seaborn as sns
    
    # Predictions
    predictions = model.predict(images)
    predicted_classes = np.argmax(predictions, axis=1)
    
    # Classification report
    print("\n📊 Classification Report:")
    print(classification_report(labels, predicted_classes, target_names=CLASS_NAMES))
    
    # Confusion matrix
    cm = confusion_matrix(labels, predicted_classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.show()

# ========= MAIN =========
def main():
    print("🧹 TRASH CLASSIFICATION MODEL TRAINING")
    print("=" * 50)
    
    # Check if dataset exists
    if not os.path.exists(DATA_DIR):
        print(f"❌ Dataset directory '{DATA_DIR}' not found!")
        print("Please run data_collector.py first to collect images.")
        return
    
    # Train model
    history, model = train_model()
    
    # Load data for evaluation
    images, labels = load_and_prepare_data()
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate model
    evaluate_model(model, images, labels)
    
    print(f"\n🎉 Training completed!")
    print(f"📁 Model saved as: {MODEL_SAVE_PATH}")
    print(f"🔮 You can now use this model in your trash segregation system!")

if __name__ == "__main__":
    main()