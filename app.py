# ===============================
# Wine Cultivar Prediction - Flask App
# app.py
# ===============================

from flask import Flask, render_template, request
import pickle
import numpy as np

# Initialize app
app = Flask(__name__)

# Load saved model and scaler
with open('model/wine_cultivar_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Home route
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        input_features = [
            float(request.form['alcohol']),
            float(request.form['malic_acid']),
            float(request.form['ash']),
            float(request.form['magnesium']),
            float(request.form['flavanoids']),
            float(request.form['color_intensity'])
        ]

        # Scale input
        input_scaled = scaler.transform([input_features])

        # Predict
        prediction = model.predict(input_scaled)[0]

        # Map prediction to cultivar
        cultivar_map = {0: 'Cultivar 0', 1: 'Cultivar 1', 2: 'Cultivar 2'}
        result = cultivar_map[prediction]

        return render_template('index.html', prediction_text=f'Predicted Wine Cultivar: {result}')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

# Run the app
# In app.py, at the end
if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)

