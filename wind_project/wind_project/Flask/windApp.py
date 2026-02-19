"""
windApp.py - Flask Server-Side Application
Wind Category Prediction Web App
"""

from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# ─── Load Model & Preprocessors ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, 'wind_model.sav'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, 'scaler.sav'), 'rb') as f:
    scaler = pickle.load(f)

with open(os.path.join(BASE_DIR, 'target_encoder.sav'), 'rb') as f:
    target_encoder = pickle.load(f)

# Wind category descriptions
CATEGORY_INFO = {
    'Calm':        {'icon': '🌤️', 'color': '#2ecc71', 'speed': '< 5 km/h',  'desc': 'Perfectly still. Ideal for all outdoor activities.'},
    'Light':       {'icon': '🍃', 'color': '#3498db', 'speed': '5–15 km/h', 'desc': 'Gentle breeze. Great for outdoor activities.'},
    'Moderate':    {'icon': '🌬️', 'color': '#f39c12', 'speed': '15–25 km/h','desc': 'Noticeable wind. Small branches sway.'},
    'Strong':      {'icon': '💨', 'color': '#e67e22', 'speed': '25–40 km/h','desc': 'Difficult to walk against. Use caution outdoors.'},
    'Very Strong': {'icon': '🌪️', 'color': '#e74c3c', 'speed': '> 40 km/h', 'desc': 'Dangerous conditions. Stay indoors if possible.'},
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        temperature   = float(request.form['temperature'])
        humidity      = float(request.form['humidity'])
        pressure      = float(request.form['pressure'])
        wind_speed    = float(request.form['wind_speed'])
        wind_direction= float(request.form['wind_direction'])

        features = np.array([[temperature, humidity, pressure, wind_speed, wind_direction]])
        features_scaled = scaler.transform(features)

        prediction_encoded = model.predict(features_scaled)[0]
        prediction = target_encoder.inverse_transform([prediction_encoded])[0]

        proba = model.predict_proba(features_scaled)[0]
        confidence = round(max(proba) * 100, 1)

        info = CATEGORY_INFO.get(prediction, {
            'icon': '❓', 'color': '#95a5a6',
            'speed': 'N/A', 'desc': 'Unknown category'
        })

        return render_template('result.html',
                               prediction=prediction,
                               confidence=confidence,
                               temperature=temperature,
                               humidity=humidity,
                               pressure=pressure,
                               wind_speed=wind_speed,
                               wind_direction=wind_direction,
                               icon=info['icon'],
                               color=info['color'],
                               speed_range=info['speed'],
                               description=info['desc'])

    except Exception as e:
        return render_template('index.html', error=f"Error: {str(e)}")

@app.route('/visualizations')
def visualizations():
    return render_template('visualizations.html')

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
