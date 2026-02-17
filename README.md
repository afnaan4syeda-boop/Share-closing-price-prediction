# Share Price Closing Prediction 📈

An end-to-end machine learning application for predicting stock closing prices using a Multi-Layer Perceptron (MLP) model with sequential data modeling.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Flask](https://img.shields.io/badge/Flask-3.1.2-green)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.8.0-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 🎯 Features

- **Sequential Data Modeling**: Uses a windowed approach with the last 10 days of closing prices to predict the next day
- **Modern Web Interface**: Clean, bold design with high readability and eye-catching gradient header
- **Real-time Predictions**: Flask API with instant prediction results
- **Trained Model**: Pre-trained on historical stock price data (Aug 2023 - Aug 2024)
- **Docker Support**: Ready for containerized deployment

## 📊 Model Performance

- **Training R² Score**: 0.9582
- **Test R² Score**: 0.3032
- **Model Type**: Multi-Layer Perceptron (MLP) Regressor
- **Architecture**: 2 hidden layers (100, 50 neurons)
- **Input**: 10 sequential closing prices
- **Output**: Next day's predicted closing price

## 🚀 Quick Start

### Local Development

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/Share-closing-price-prediction.git
cd Share-closing-price-prediction

# Install dependencies
pip install -r requirements.txt

# Run the application
python app.py

# Access at http://localhost:5000
```

### Docker Deployment

```bash
# Build the Docker image
docker build -t share-price-prediction .

# Run the container
docker run -p 7860:7860 share-price-prediction

# Access at http://localhost:7860
```

## 💡 Usage

1. Enter the last 10 closing prices in the input fields
2. Click "Predict Next Price"
3. View the predicted closing price in Indian Rupees (₹)

### Example

**Input**: `[3019.25, 3041.85, 2996.60, 3000.90, 3025.20, 2999.95, 2996.25, 2997.35, 2991.90, 2976.80]`

**Predicted Output**: `₹ 3,032.88`

## 🛠️ Technical Stack

- **Backend**: Flask (Python 3.12)
- **ML Framework**: Scikit-learn
- **Model**: MLPRegressor with MinMaxScaler normalization
- **Deployment**: Docker with Gunicorn
- **Frontend**: HTML, CSS (Modern responsive design)

## 📁 Project Structure

```
.
├── app.py                 # Flask application
├── train.py              # Model training script
├── model.pkl             # Trained MLP model
├── scaler.pkl            # MinMaxScaler for normalization
├── templates/
│   └── index.html        # Web interface
├── requirements.txt      # Python dependencies
├── Dockerfile           # Container configuration
└── README.md            # This file
```

## 🔧 Training Your Own Model

```bash
# Run the training script
python train.py

# This will generate:
# - model.pkl (trained MLP model)
# - scaler.pkl (fitted MinMaxScaler)
```

## 📝 Dataset

The model was trained on historical stock closing prices from August 31, 2023 to August 30, 2024 (252 trading days).

Dataset location: `C:\Users\student\Documents\31-08-2023-TO-31-08-2024.csv`

## 🌐 Live Demo

Check out the live demo on Hugging Face Spaces:
[https://huggingface.co/spaces/Afnaan04/Share_Price_Closing_Prediction](https://huggingface.co/spaces/Afnaan04/Share_Price_Closing_Prediction)

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Afnaan04**

## 🙏 Acknowledgments

- Built with Flask and Scikit-learn
- Deployed on Hugging Face Spaces
- UI inspired by modern web design principles

---

*Made with ❤️ for stock price prediction*
