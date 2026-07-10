
# CodeAlpha_HandwrittenCharacterRecognition

CodeAlpha Machine Learning Internship — Task 3

## Objective
Recognize handwritten digits (0-9) using a machine learning model, with an interactive web app where users can draw a digit and get a live prediction.

## Approach
- Trained a Neural Network (MLPClassifier) on the scikit-learn digits dataset (1,797 samples, 8x8 images)
- Built a Flask web app with an HTML5 canvas for live digit drawing
- Image preprocessing: crops to the drawn area, resizes to 8x8, matches training data scale

## Results
Test Accuracy: 97%

## How to run
```bash
pip install scikit-learn numpy joblib flask pillow
python train_model.py      # trains and saves the model
python app.py               # starts the web app
```
Then open http://127.0.0.1:5000 in your browser, draw a digit, and click Predict.

## Files
- `train_model.py` — trains the model
- `app.py` — Flask web server
- `templates/index.html` — drawing canvas interface
- `digit_model.pkl`, `scaler.pkl` — saved trained model

## Tech Stack
Python, scikit-learn, Flask, HTML5 Canvas, JavaScript