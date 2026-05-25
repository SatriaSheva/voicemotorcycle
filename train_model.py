import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from utils import extract_features

# Configuration
DATASET_PATH = 'dataset'
MODEL_PATH = 'knn_model.pkl'
LABEL_ENCODER_PATH = 'label_encoder.pkl'
SCALER_PATH = 'scaler.pkl'
TRAINING_DATA_PATH = 'training_data.pkl'
N_NEIGHBORS = 4

def load_data(dataset_path):
    features = []
    labels = []
    
    # Iterate through each folder in dataset (which are the class labels)
    for label in os.listdir(dataset_path):
        label_dir = os.path.join(dataset_path, label)
        if os.path.isdir(label_dir):
            print(f"Processing class: {label}")
            # Walk through the directory to find files recursively
            for root, dirs, files in os.walk(label_dir):
                for filename in files:
                    if filename.lower().endswith(('.wav', '.mp3', '.m4a')):
                        file_path = os.path.join(root, filename)
                        print(f"  Extracting: {filename}", end='\r')
                        data = extract_features(file_path)
                        if data is not None:
                            features.append(data)
                            labels.append(label)
            print(f"\nFinished class: {label}")
    
    return np.array(features), np.array(labels)

def train():
    print("Loading dataset...")
    X, y = load_data(DATASET_PATH)
    
    if len(X) == 0:
        print("No data found! Check dataset path.")
        return

    print(f"Data loaded: {len(X)} samples.")
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Save label encoder for inference
    joblib.dump(le, LABEL_ENCODER_PATH)
    print(f"Label encoder saved to {LABEL_ENCODER_PATH}")

    # Calculate and save class means for comparison
    class_means = {}
    for class_name in le.classes_:
        class_idx = le.transform([class_name])[0]
        class_features = X[y_encoded == class_idx]
        if len(class_features) > 0:
            class_means[class_name] = np.mean(class_features, axis=0)
    joblib.dump(class_means, 'class_means.pkl')
    print("Class means saved to class_means.pkl")

    # Feature Scaling
    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Save the scaler
    joblib.dump(scaler, SCALER_PATH)
    print(f"Scaler saved to {SCALER_PATH}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=5342)
    
    # Save exact training data used for KNN distance index mapping
    y_train_strings = le.inverse_transform(y_train)
    joblib.dump({'X_train': X_train, 'y_train_labels': y_train_strings}, TRAINING_DATA_PATH)
    print(f"Training metadata saved to {TRAINING_DATA_PATH}")
    
    print("Training KNN Model...")
    knn = KNeighborsClassifier(n_neighbors=N_NEIGHBORS, weights='distance')
    knn.fit(X_train, y_train)
    
    print("Evaluating Model...")
    y_pred = knn.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    joblib.dump(knn, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()
