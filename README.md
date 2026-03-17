# Placement Eligibility Predictor

A machine learning web application that predicts student placement eligibility using Logistic Regression and Decision Tree Classifier.

## Project Structure
```
placement_predictor/
├── app.py                      ← Flask web server (run this)
├── train_model.py              ← Model training script
├── requirements.txt            ← Python dependencies
├── data/
│   ├── placement_data.csv      ← Training dataset (auto-generated)
│   └── generate_dataset.py     ← Dataset generator script
├── model/
│   ├── logistic_model.pkl      ← Trained Logistic Regression model
│   ├── decision_tree_model.pkl ← Trained Decision Tree model
│   ├── scaler.pkl              ← StandardScaler for LR
│   └── model_metadata.json     ← Metrics & feature importance
├── templates/
│   └── index.html              ← Main HTML page (Jinja2)
└── static/
    ├── css/style.css           ← Stylesheet
    └── js/app.js               ← Frontend JavaScript
```


