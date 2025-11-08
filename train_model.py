"""
Script to train and save the Heart Failure Mortality Prediction Model
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras import callbacks
import pickle
import os

def train_and_save_model():
    """Train the model and save it along with the scaler"""
    
    # Load data
    print("Loading data...")
    data_df = pd.read_csv("heart_failure_clinical_records_dataset.csv")
    
    # Prepare features and target
    X = data_df.drop(["DEATH_EVENT"], axis=1)
    y = data_df["DEATH_EVENT"]
    
    # Scale features
    print("Scaling features...")
    col_name = list(X.columns)
    s_scaler = StandardScaler()
    x_scaled = s_scaler.fit_transform(X)
    x_scaled = pd.DataFrame(x_scaled, columns=col_name)
    
    # Split data
    print("Splitting data...")
    x_train, x_test, y_train, y_test = train_test_split(x_scaled, y, test_size=0.3, random_state=42)
    
    # Build ANN model
    print("Building model...")
    early_stopping = callbacks.EarlyStopping(
        min_delta=0.001, patience=20, restore_best_weights=True)
    
    model = Sequential()
    model.add(Dense(units=16, kernel_initializer='uniform', activation='relu', input_dim=12))
    model.add(Dense(units=8, kernel_initializer='uniform', activation='relu'))
    model.add(Dropout(0.25))
    model.add(Dense(units=8, kernel_initializer='uniform', activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(units=1, kernel_initializer='uniform', activation='sigmoid'))
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # Train model
    print("Training model...")
    history = model.fit(
        x_train, y_train, 
        batch_size=25, 
        epochs=100, 
        callbacks=[early_stopping], 
        validation_split=0.25,
        verbose=1
    )
    
    # Evaluate model
    print("Evaluating model...")
    y_pred = model.predict(x_test)
    y_pred = (y_pred > 0.5).astype(int)
    
    from sklearn.metrics import accuracy_score, classification_report
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model
    print("\nSaving model...")
    model.save('heart_failure_model.h5')
    
    # Save scaler
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(s_scaler, f)
    
    # Save feature names for reference
    with open('feature_names.pkl', 'wb') as f:
        pickle.dump(col_name, f)
    
    print("Model and scaler saved successfully!")
    print("Files created:")
    print("  - heart_failure_model.h5")
    print("  - scaler.pkl")
    print("  - feature_names.pkl")
    
    return model, s_scaler, col_name

if __name__ == "__main__":
    # Check if dataset exists
    if not os.path.exists("heart_failure_clinical_records_dataset.csv"):
        print("Error: heart_failure_clinical_records_dataset.csv not found!")
        print("Please ensure the dataset file is in the current directory.")
    else:
        train_and_save_model()

