from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

model = None

# Home route
@app.route('/')
def home():
    return render_template('index.html')

# Train model
@app.route('/train', methods=['POST'])
def train():
    global model
    try:
        file = request.files['file']
        df = pd.read_csv(file)

        # Assume last column is target
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        model = LogisticRegression(max_iter=1000)
        model.fit(X, y)

        # Save model
        with open('model.pkl', 'wb') as f:
            pickle.dump(model, f)

        return jsonify({"message": "Model trained successfully"})

    except Exception as e:
        return jsonify({"error": str(e)})

# Prediction
@app.route('/predict_manual', methods=['POST'])
def predict():
    global model
    try:
        data = request.get_json()
        features = np.array(data['features']).reshape(1, -1)

        # Load model if not in memory
        if model is None:
            with open('model.pkl', 'rb') as f:
                model = pickle.load(f)

        prediction = model.predict(features)

        result = "Disease Detected" if prediction[0] == 1 else "No Disease"

        return jsonify({"prediction": result})

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)