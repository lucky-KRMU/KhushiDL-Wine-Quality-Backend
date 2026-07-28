import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import keras
import numpy as np

app = Flask(__name__)
# Enable CORS for all routes so the frontend can interact with it
CORS(app)

# Dictionary to store preloaded models
MODELS = {}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_models():
    # Helper to load red wine model
    try:
        model_path = os.path.join(BASE_DIR, 'models', 'red_v1.keras')
        if os.path.exists(model_path):
            MODELS['red'] = keras.models.load_model(model_path)
            print("Red wine model loaded successfully.")
        else:
            print(f"Red wine model not found at: {model_path}")
    except Exception as e:
        print(f"Error loading red wine model: {e}")

    # Helper to load white wine model
    try:
        model_path = os.path.join(BASE_DIR, 'models', 'white_v1.keras')
        if os.path.exists(model_path):
            MODELS['white'] = keras.models.load_model(model_path)
            print("White wine model loaded successfully.")
        else:
            print(f"White wine model not found at: {model_path}")
    except Exception as e:
        print(f"Error loading white wine model: {e}")

# Load models at startup
load_models()

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint to verify server status and model loading."""
    return jsonify({
        'status': 'healthy',
        'models_loaded': {
            'red': 'red' in MODELS and MODELS['red'] is not None,
            'white': 'white' in MODELS and MODELS['white'] is not None
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Predict wine quality based on physicochemical properties."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided in the request body'}), 400

        wine_type = data.get('wineType', 'red').lower()
        if wine_type not in ['red', 'white']:
            return jsonify({'error': f"Invalid wine type '{wine_type}'. Must be 'red' or 'white'"}), 400

        model = MODELS.get(wine_type)
        if model is None:
            return jsonify({'error': f"Model for '{wine_type}' wine is not loaded on the server"}), 500

        # Extract features in the exact order required by the dataset:
        # 1 - fixed acidity
        # 2 - volatile acidity
        # 3 - citric acid
        # 4 - residual sugar
        # 5 - chlorides
        # 6 - free sulfur dioxide
        # 7 - total sulfur dioxide
        # 8 - density
        # 9 - pH
        # 10 - sulphates
        # 11 - alcohol
        try:
            features = [
                float(data['fixedAcidity']),
                float(data['volatileAcidity']),
                float(data['citricAcid']),
                float(data['residualSugar']),
                float(data['chlorides']),
                float(data['freeSulfurDioxide']),
                float(data['totalSulfurDioxide']),
                float(data['density']),
                float(data['pH']),
                float(data['sulphates']),
                float(data['alcohol'])
            ]
        except KeyError as e:
            return jsonify({'error': f"Missing required parameter: {e.args[0]}"}), 400
        except (ValueError, TypeError) as e:
            return jsonify({'error': f"Invalid numerical value in parameters: {str(e)}"}), 400

        # Convert features list to a numpy array of shape (1, 11)
        input_data = np.array([features])

        # Perform inference
        prediction = model.predict(input_data, verbose=0)
        predicted_quality = float(prediction[0][0])

        return jsonify({
            'success': True,
            'predicted_quality': predicted_quality,
            'rounded_quality': int(round(predicted_quality)),
            'wine_type': wine_type
        })

    except Exception as e:
        return jsonify({'error': f"Internal server error occurred: {str(e)}"}), 500

if __name__ == '__main__':
    # Listen on all interfaces (0.0.0.0) so it's accessible across WSL boundary
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
