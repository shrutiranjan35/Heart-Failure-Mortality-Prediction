# Heart Failure Mortality Prediction - Streamlit App

A web application for predicting heart failure patient mortality using a deep learning neural network model.

## Features

- 🎯 Interactive web interface built with Streamlit
- 🤖 Deep learning model (ANN) for mortality prediction
- 📊 Real-time risk assessment with probability scores
- 📝 Easy-to-use form for patient data input
- 💡 Clear interpretation of results

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

Make sure you have the dataset file `heart_failure_clinical_records_dataset.csv` in the project directory.

### 3. Train and Save the Model

Before running the Streamlit app, you need to train and save the model:

```bash
python train_model.py
```

This will create:
- `heart_failure_model.h5` - The trained neural network model
- `scaler.pkl` - The feature scaler used for preprocessing
- `feature_names.pkl` - List of feature names

### 4. Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

## Usage

1. Fill in all patient information in the form:
   - Age
   - Sex (Male/Female)
   - Medical conditions (Anaemia, Diabetes, High Blood Pressure, Smoking)
   - Lab values (Creatinine Phosphokinase, Ejection Fraction, Platelets, Serum Creatinine, Serum Sodium)
   - Follow-up period (Time)

2. Click the "Predict Mortality Risk" button

3. View the prediction results:
   - Risk level (High/Low)
   - Probability percentage
   - Interpretation of results
   - Input summary

## Model Information

- **Model Type**: Artificial Neural Network (ANN)
- **Architecture**: 
  - Input layer: 12 features
  - Hidden layers: 16, 8, 8 neurons
  - Output layer: 1 neuron (sigmoid activation)
  - Dropout layers for regularization
- **Training**: 100 epochs with early stopping
- **Performance**: ~76% accuracy on test set

## Features Used

1. Age
2. Anaemia (0/1)
3. Creatinine Phosphokinase
4. Diabetes (0/1)
5. Ejection Fraction
6. High Blood Pressure (0/1)
7. Platelets
8. Serum Creatinine
9. Serum Sodium
10. Sex (0=Female, 1=Male)
11. Smoking (0/1)
12. Time (follow-up period in days)

## Disclaimer

⚠️ **This tool is for educational and research purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment.**

## Files

- `app.py` - Streamlit web application
- `train_model.py` - Script to train and save the model
- `requirements.txt` - Python dependencies
- `Predicting Mortality Of Heart Failure Patients .ipynb` - Original Jupyter notebook

