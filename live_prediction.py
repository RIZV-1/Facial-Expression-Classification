import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model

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

# Function to load the saved model
def load_emotion_model(model_path='models/emotion_model.h5'):
    print(f"Loading model from {model_path}")
    return load_model(model_path)

# Improved live camera testing function
def run_live_prediction(model_path='models/emotion_model.h5'):
    model = load_emotion_model(model_path)
    # Define emotion dictionary
    emotion_dict = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 
                   4: 'sad', 5: 'surprise', 6: 'neutral'}
    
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

if __name__ == "__main__":
    # Check if model exists and run live prediction
    model_path = 'models/emotion_model.h5'
    if os.path.exists(model_path):
        run_live_prediction(model_path)
    else:
        print(f"Model not found at {model_path}. Please train the model first.") 