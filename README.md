# Customer Churn Prediction System

## Overview
A machine learning classification application that estimates whether a customer is likely to discontinue a service.

## Features
- Data preprocessing
- Categorical encoding and numerical scaling
- Random Forest classification
- Accuracy, precision, recall, F1 and ROC-AUC evaluation
- Interactive Streamlit prediction interface

## Run locally
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Dataset
`data/customer_churn.csv` is a synthetic demonstration dataset created for this internship project.

## Deployment
The app is Streamlit-compatible and can be deployed using Streamlit Community Cloud or another Python web host.
