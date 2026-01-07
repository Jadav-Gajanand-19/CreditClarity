from flask import Flask, request, jsonify, render_template
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
import json
import os

app = Flask(__name__)

# Load the machine learning model
try:
    with open('model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
except FileNotFoundError:
    print("Model file not found. Please train the model first.")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Get data from request
        data = request.get_json()
        
        # Convert to DataFrame
        df = pd.DataFrame([data])
        
        # Preprocess data (you'll need to adjust this based on your model's requirements)
        # Example preprocessing steps:
        # - Handle categorical variables
        # - Scale numerical features
        # - Handle missing values
        
        # Make prediction
        prediction = model.predict(df)
        
        # Return prediction
        return jsonify({
            'prediction': prediction.tolist(),
            'success': True
        })
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'success': False
        }), 400

@app.route('/generate_report', methods=['POST'])
def generate_report():
    try:
        # Get data from request
        data = request.get_json()
        
        # Generate report (implement your PDF generation logic here)
        # For example:
        # report = generate_pdf_report(data)
        
        return jsonify({
            'success': True,
            'message': 'Report generated successfully'
        })
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'success': False
        }), 400

if __name__ == '__main__':
    app.run(debug=True)
