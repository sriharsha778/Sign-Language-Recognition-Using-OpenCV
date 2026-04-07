# main.py
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import pandas as pd
import numpy as np
from config import MODEL_PATH
from sklearn.model_selection import train_test_split

# We have 21 landmarks * 2 (x,y) = 42 features
NUM_FEATURES = 42
NUM_CLASSES = 10

def build_model():
    """
    Builds a simple Deep Neural Network for landmark classification.
    It's blazing fast, requires far fewer parameters than CNNs, 
    and handles coordinate data perfectly.
    """
    model = models.Sequential([
        layers.Input(shape=(NUM_FEATURES,)),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    return model

def train():
    csv_file = "landmarks.csv"
    print(f"🚀 Loading feature data from {csv_file}...")
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"❌ Could not find {csv_file}. Please run extract_landmarks.py first.")
        return
        
    # Split features and labels
    X = df.drop('label', axis=1).values
    y_raw = df['label'].values
    
    # Convert labels to categorical
    # E.g., '0' -> 0, '1' -> 1
    y_int = np.array([int(val) for val in y_raw])
    y = tf.keras.utils.to_categorical(y_int, num_classes=NUM_CLASSES)
    
    # Split into train/validation
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training on {len(X_train)} samples, validating on {len(X_val)} samples.")

    # Build and compile model
    model = build_model()
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    my_callbacks = [
        callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        callbacks.ModelCheckpoint(filepath=MODEL_PATH, monitor='val_accuracy', save_best_only=True)
    ]

    # Train
    print("🚀 Starting training on landmark data...")
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100, # More epochs because early stopping will catch it, dense models train fast
        batch_size=32,
        callbacks=my_callbacks
    )

    # Save final model
    print(f"✅ Training complete. Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()

