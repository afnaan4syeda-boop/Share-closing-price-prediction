from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model and scaler
MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"

model = None
scaler = None

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("Model and scaler loaded successfully.")
    except Exception as e:
        print(f"Error loading model artifacts: {e}")
else:
    print("Error: Model or scaler file not found. Please run train.py first.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({'error': 'Model or scaler not loaded. Please ensure train.py has been run.'}), 503

    try:
        data = request.json
        # Expecting a list of 10 prices
        prices = data.get('prices')
        
        if not prices or len(prices) != 10:
            return jsonify({'error': 'Please provide exactly 10 historical prices.'}), 400
        
        # Convert to numpy array and reshape
        prices_arr = np.array(prices).reshape(-1, 1)
        
        # Scale the input
        scaled_input = scaler.transform(prices_arr)
        
        # Prepare for model (reshape to window)
        model_input = scaled_input.flatten().reshape(1, -1)
        
        # Predict
        prediction_scaled = model.predict(model_input)
        
        # Inverse scale the prediction
        # Scale back requires a 2D array
        prediction = scaler.inverse_transform(prediction_scaled.reshape(-1, 1))
        
        return jsonify({'prediction': float(prediction[0, 0])})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
