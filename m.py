import os
import time
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import cv2

# Enable GPU
print("Checking for GPU...")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Set memory growth to prevent taking all GPU memory
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU(s) detected: {len(gpus)}")
        print(f"GPU details: {gpus}")
    except RuntimeError as e:
        print(f"Error setting up GPU: {e}")
else:
    print("No GPU detected. Running on CPU.")

# Create model directory
os.makedirs('models', exist_ok=True)

# Define image parameters
img_size = (48, 48)
batch_size = 32

train_dir = 'FER2013/train'
test_dir = 'FER2013/test'

# Data augmentation for training data
train_datagen = ImageDataGenerator(rescale=1./255,
                                   validation_split=0.2,
                                   horizontal_flip=True)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    color_mode='grayscale',
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True)

val_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    color_mode='grayscale',
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=True)

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=img_size,
    color_mode='grayscale',
    batch_size=1,
    class_mode='categorical',
    shuffle=False)

# Print dataset details
print(f"Number of training samples: {train_generator.samples}")
print(f"Number of validation samples: {val_generator.samples}")
print(f"Number of test samples: {test_generator.samples}")
print(f"Class indices: {train_generator.class_indices}")

# Create a custom callback to track time and display metrics
class TimeHistory(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs={}):
        self.times = []
        self.epoch_times = []
        
    def on_epoch_begin(self, epoch, logs={}):
        self.epoch_start_time = time.time()
        
    def on_epoch_end(self, epoch, logs={}):
        epoch_time = time.time() - self.epoch_start_time
        self.epoch_times.append(epoch_time)
        print(f"\nEpoch {epoch+1} completed in {epoch_time:.2f} seconds")
        print(f"Training accuracy: {logs.get('accuracy'):.4f}, loss: {logs.get('loss'):.4f}")
        print(f"Validation accuracy: {logs.get('val_accuracy'):.4f}, loss: {logs.get('val_loss'):.4f}")
        
    def on_train_end(self, logs={}):
        print(f"\nTotal training time: {sum(self.epoch_times):.2f} seconds")
        print(f"Average time per epoch: {np.mean(self.epoch_times):.2f} seconds")

# Rest of your code (model definition) remains unchanged
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Dropout,
                                     Flatten, Dense, BatchNormalization)

model = Sequential()

# Block 1
model.add(Conv2D(64, (3,3), activation='relu', padding='same', input_shape=(48,48,1)))
model.add(BatchNormalization())
model.add(Conv2D(64, (3,3), activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.25))

# Block 2
model.add(Conv2D(128, (3,3), activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(Conv2D(128, (3,3), activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.25))

# Block 3
model.add(Conv2D(256, (3,3), activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(Conv2D(256, (3,3), activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.25))

# Dense Layers
model.add(Flatten())
model.add(Dense(1024, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.5))
model.add(Dense(512, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.5))
model.add(Dense(7, activation='softmax'))

# Model summary
model.summary()

# Compile with mixed precision for faster training on GPU
tf.keras.mixed_precision.set_global_policy('mixed_float16')
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Improved callbacks
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

time_callback = TimeHistory()
model_path = 'modelssss/emotion_model.h5'

callbacks = [
    EarlyStopping(patience=15, restore_best_weights=True, verbose=1),
    ModelCheckpoint(model_path, save_best_only=True, monitor='val_accuracy', verbose=1),
    ReduceLROnPlateau(factor=0.2, patience=5, min_lr=0.00001, verbose=1),
    time_callback
]

# Train with GPU
print("\nStarting training with GPU acceleration...")
total_start_time = time.time()

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=20,
    callbacks=callbacks,
    verbose=1
)

total_training_time = time.time() - total_start_time
print(f"Total training process completed in {total_training_time/60:.2f} minutes")

# Save the final model
model.save('modelssss/emotion_model_final.h5')
print("Final model saved to modelssss/emotion_model_final.h5")

# Evaluate on test data
print("\nEvaluating on test data...")
loss, acc = model.evaluate(test_generator)
print(f"Test Accuracy: {acc:.4f}, Loss: {loss:.4f}")

# Visualize training history
def plot_training_history(history):
    plt.figure(figsize=(12, 5))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('modelssss/training_history.png')
    plt.show()

print("\nPlotting training history...")
plot_training_history(history)

# Generate and plot confusion matrix
print("\nGenerating confusion matrix...")
y_true = test_generator.classes
y_pred = np.argmax(model.predict(test_generator), axis=1)

class_names = list(test_generator.class_indices.keys())
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.tight_layout()
plt.savefig('modelssss/confusion_matrix.png')
plt.show()

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# Function to load the saved model
def load_emotion_model(model_path='modelssss/emotion_model.h5'):
    print(f"Loading model from {model_path}")
    return load_model(model_path)

# Improved live camera testing function
def run_live_prediction(model_path='modelssss/emotion_model.h5'):
    model = load_emotion_model(model_path)
    emotion_dict = {v:k for k,v in train_generator.class_indices.items()}
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    
    print("Starting live prediction. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture image")
            break
            
        # Create a copy for displaying results
        display = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        
        # Add FPS information
        font = cv2.FONT_HERSHEY_SIMPLEX
        fps = cap.get(cv2.CAP_PROP_FPS)
        cv2.putText(display, f"FPS: {fps:.2f}", (10, 25), font, 0.7, (0, 255, 0), 2)
        
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                roi = gray[y:y+h, x:x+w]
                if roi.size == 0:
                    continue
                    
                # Resize for model input
                roi = cv2.resize(roi, (48, 48)) / 255.0
                roi = roi.reshape(1, 48, 48, 1)
                
                # Make prediction
                prediction = model.predict(roi, verbose=0)
                emotion = emotion_dict[np.argmax(prediction)]
                confidence = np.max(prediction) * 100
                
                # Draw face rectangle
                cv2.rectangle(display, (x, y), (x+w, y+h), (255, 0, 0), 2)
                
                # Display prediction with confidence
                text = f"{emotion} ({confidence:.1f}%)"
                y_offset = max(y - 10, 20)
                cv2.putText(display, text, (x, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        else:
            # No face detected
            cv2.putText(display, "No face detected", (30, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('Live Emotion Recognition', display)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Live prediction stopped")

# Uncomment to run live prediction after training
# print("\nStarting live prediction...")
# run_live_prediction('models/emotion_model.h5')



