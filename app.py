"""
Streamlit App for Heart Failure Risk Prediction
"""
import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
from tensorflow.keras.models import load_model

# Page configuration
st.set_page_config(
    page_title="Heart Failure Risk Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin-top: 2rem;
    }
    .high-risk {
        color: #ff0000;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .moderate-risk {
        color: #ff8800;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .low-risk {
        color: #00aa00;
        font-weight: bold;
        font-size: 1.5rem;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load the trained model and scaler"""
    try:
        model = load_model('heart_failure_model.h5')
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        return model, scaler, feature_names
    except FileNotFoundError as e:
        st.error(f"Model files not found: {e}")
        st.info("Please run 'train_model.py' first to train and save the model.")
        return None, None, None

def predict_heart_failure_risk(features, model, scaler):
    """Make prediction using the model"""
    # Scale features
    features_scaled = scaler.transform([features])
    # Predict
    prediction = model.predict(features_scaled, verbose=0)
    probability = prediction[0][0]
    predicted_class = 1 if probability > 0.5 else 0
    return predicted_class, probability

def main():
    # Header
    st.markdown('<h1 class="main-header">❤️ Heart Failure Risk Prediction</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load models
    model, scaler, feature_names = load_models()
    
    if model is None:
        st.stop()
    
    # Sidebar for information
    with st.sidebar:
        st.header("📊 About")
        st.markdown("""
        This application predicts the heart failure risk for patients 
        using a deep learning neural network model.
        
        **Features Used:**
        - Age
        - Anaemia
        - Creatinine Phosphokinase
        - Diabetes
        - Ejection Fraction
        - High Blood Pressure
        - Platelets
        - Serum Creatinine
        - Serum Sodium
        - Sex
        - Smoking
        - Time (follow-up period)
        """)
        st.markdown("---")
        st.header("ℹ️ Instructions")
        st.markdown("""
        1. Fill in all the patient information in the form
        2. Click 'Predict Heart Failure Risk' button
        3. View the prediction results
        """)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📝 Patient Information")
        
        # Create form for input
        with st.form("prediction_form"):
            # Age
            age = st.number_input("Age", min_value=0, max_value=120, value=50, step=1)
            
            # Sex
            sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
            
            # Anaemia
            anaemia = st.selectbox("Anaemia", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            
            # Diabetes
            diabetes = st.selectbox("Diabetes", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            
            # High Blood Pressure
            high_blood_pressure = st.selectbox("High Blood Pressure", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            
            # Smoking
            smoking = st.selectbox("Smoking", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            
            # Creatinine Phosphokinase
            creatinine_phosphokinase = st.number_input(
                "Creatinine Phosphokinase (mcg/L)", 
                min_value=0, 
                max_value=10000, 
                value=250, 
                step=1,
                help="Normal range: 10-120 mcg/L"
            )
            
            # Ejection Fraction
            ejection_fraction = st.number_input(
                "Ejection Fraction (%)", 
                min_value=0, 
                max_value=100, 
                value=38, 
                step=1,
                help="Normal range: 50-70%"
            )
            
            # Platelets
            platelets = st.number_input(
                "Platelets (kiloplatelets/mL)", 
                min_value=0.0, 
                max_value=1000000.0, 
                value=263358.0, 
                step=1000.0,
                help="Normal range: 150,000-450,000 kiloplatelets/mL"
            )
            
            # Serum Creatinine
            serum_creatinine = st.number_input(
                "Serum Creatinine (mg/dL)", 
                min_value=0.0, 
                max_value=10.0, 
                value=1.1, 
                step=0.1,
                help="Normal range: 0.6-1.2 mg/dL (men), 0.5-1.1 mg/dL (women)"
            )
            
            # Serum Sodium
            serum_sodium = st.number_input(
                "Serum Sodium (mEq/L)", 
                min_value=0, 
                max_value=200, 
                value=136, 
                step=1,
                help="Normal range: 135-145 mEq/L"
            )
            
            # Time
            time = st.number_input(
                "Follow-up Period (days)", 
                min_value=0, 
                max_value=1000, 
                value=4, 
                step=1,
                help="Days until heart failure event or end of follow-up"
            )
            
            # Submit button
            submitted = st.form_submit_button("🔮 Predict Heart Failure Risk", use_container_width=True)
    
    with col2:
        st.header("📈 Prediction Results")
        
        if submitted:
            # Prepare features in the correct order
            features = np.array([
                age,
                anaemia,
                creatinine_phosphokinase,
                diabetes,
                ejection_fraction,
                high_blood_pressure,
                platelets,
                serum_creatinine,
                serum_sodium,
                sex,
                smoking,
                time
            ])
            
            # Make prediction
            predicted_class, probability = predict_heart_failure_risk(features, model, scaler)
            
            # Display results
            st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
            
            # Probability
            prob_percent = float(probability) * 100
            
            # Risk level classification based on probability ranges
            if prob_percent < 40:
                risk_level = "LOW RISK"
                risk_color_class = "low-risk"
                risk_icon = "✅"
                risk_message = f"✅ The model predicts a **LOW RISK** of heart failure for this patient."
                risk_box = st.success
            elif prob_percent <= 60:
                risk_level = "MODERATE RISK"
                risk_color_class = "moderate-risk"
                risk_icon = "⚠️"
                risk_message = f"⚠️ The model predicts a **MODERATE RISK** of heart failure for this patient."
                risk_box = st.warning
            else:
                risk_level = "HIGH RISK"
                risk_color_class = "high-risk"
                risk_icon = "🚨"
                risk_message = f"🚨 The model predicts a **HIGH RISK** of heart failure for this patient."
                risk_box = st.error
            
            # Display risk level
            st.markdown(f'<p class="{risk_color_class}">{risk_icon} {risk_level} - Heart Failure Risk: {prob_percent:.2f}%</p>', unsafe_allow_html=True)
            risk_box(risk_message)
            
            # Probability visualization
            st.markdown("---")
            st.subheader("📊 Prediction Probability")
            
            # Progress bar
            st.progress(float(probability))
            st.metric("Heart Failure Risk Probability", f"{prob_percent:.2f}%")
            
            # Interpretation
            st.markdown("---")
            st.subheader("💡 Interpretation")
            if prob_percent < 40:
                st.info(f"Based on the patient's information, there is a **{prob_percent:.1f}%** probability of a heart failure event occurring. The patient appears to be at lower risk, but regular monitoring is still recommended.")
            elif prob_percent <= 60:
                st.warning(f"Based on the patient's information, there is a **{prob_percent:.1f}%** probability of a heart failure event occurring. This is a **moderate risk** level, indicating the patient should be closely monitored and may benefit from preventive care and regular check-ups.")
            else:
                st.error(f"Based on the patient's information, there is a **{prob_percent:.1f}%** probability of a heart failure event occurring. This patient may require immediate medical attention and close monitoring.")
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Feature importance visualization (simplified)
            st.markdown("---")
            st.subheader("📋 Input Summary")
            input_data = pd.DataFrame({
                'Feature': feature_names,
                'Value': features
            })
            st.dataframe(input_data, use_container_width=True, hide_index=True)
        else:
            st.info("👈 Please fill in the patient information on the left and click 'Predict Heart Failure Risk' to get started.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p>⚠️ <strong>Disclaimer:</strong> This tool is for educational and research purposes only. 
        It should not be used as a substitute for professional medical advice, diagnosis, or treatment.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

