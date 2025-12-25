from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load('cgpa_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    sleep = float(request.form['sleep'])
    study = float(request.form['study'])
    extra = float(request.form['extra'])

    features = np.array([[sleep, study, extra]])
    prediction = model.predict(features)[0]
    return render_template('index.html', prediction=round(prediction, 2))

if __name__ == '__main__':
    app.run(debug=True)
