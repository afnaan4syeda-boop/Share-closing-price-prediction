import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
import joblib
import os

# Configuration
DATA_PATH = r"C:\Users\student\Documents\31-08-2023-TO-31-08-2024.csv"
WINDOW_SIZE = 10
MODEL_SAVE_PATH = "model.pkl"
SCALER_SAVE_PATH = "scaler.pkl"

def load_and_preprocess_data(file_path):
    # Load data
    df = pd.read_csv(file_path)
    
    # Strip column names
    df.columns = df.columns.str.strip()
    
    # Clean Close Price: remove commas and convert to float
    df['Close Price'] = df['Close Price'].str.replace(',', '').astype(float)
    
    # Sort by date (assuming sequential data in CSV)
    # The Date format in CSV is 31-Aug-23
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%b-%y')
    df = df.sort_values('Date')
    
    data = df['Close Price'].values.reshape(-1, 1)
    
    # Normalize data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    return scaled_data, scaler

def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size, 0])
        y.append(data[i + window_size, 0])
    return np.array(X), np.array(y)

def train_model():
    print("Loading data...")
    scaled_data, scaler = load_and_preprocess_data(DATA_PATH)
    
    print(f"Creating sequences with window size {WINDOW_SIZE}...")
    X, y = create_sequences(scaled_data, WINDOW_SIZE)
    
    # Split into train and test
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    print("Training MLP model...")
    model = MLPRegressor(
        hidden_layer_sizes=(100, 50),
        activation='relu',
        solver='adam',
        max_iter=1000,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Evaluation
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"Train R^2 Score: {train_score:.4f}")
    print(f"Test R^2 Score: {test_score:.4f}")
    
    # Save model and scaler
    joblib.dump(model, MODEL_SAVE_PATH)
    joblib.dump(scaler, SCALER_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")
    print(f"Scaler saved to {SCALER_SAVE_PATH}")

if __name__ == "__main__":
    train_model()
