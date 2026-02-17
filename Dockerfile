FROM python:3.12-slim

WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY app.py .
COPY train.py .
COPY templates/ templates/
COPY model.pkl .
COPY scaler.pkl .

# Expose port
EXPOSE 7860

# Run the application with gunicorn
CMD ["gunicorn", "-b", "0.0.0.0:7860", "app:app"]
