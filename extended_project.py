import streamlit as st
import pandas as pd
import joblib

model = joblib.load("Logistic_regression_model.pkl")
label_encoder = joblib.load('label_encoder.pkl')
scaler = joblib.load('scaler.pkl')
st.markdown("<h1 style='text-align:center'>BMI Calculator</h1>", unsafe_allow_html=True)
st.divider()
st.markdown(
    "<div style='image:center'><img src='https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQbGn-ET3-i2qJbYULx1xxzU9KUQLoAj_7-Fw&s' width='500'/></div>",
    unsafe_allow_html=True
)
st.divider()

with st.form("Fill in the following details:"):
    name = st.text_input("Enter your name:", placeholder='e.g. Person')
    height= st.number_input("Enter your height in Meters:")
    weight = st.number_input("Enter your weight in Kgs:")
    age = st.slider("Enter your age:", 0 , 100 , 18)
    gender = st.radio("Select your gender:", ['Male' , 'Female'])
    
    if st.form_submit_button("Calculate"):
        if height == 0 or weight == 0 or age == 0:
            st.error('Invalid height, weight or age.')
        else:
            gender_encoder = label_encoder.transform([gender])[0]
            input_data = pd.DataFrame([[gender_encoder , age , height, weight]], columns=['Gender', 'Age', 'Height_m', 'Weight_kg'])
            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)[0]
            probabilities = model.predict_proba(input_scaled)[0]
            confidence    = round(max(probabilities) * 100, 2)
            st.write(f'Hello {name}!')
            if prediction == 0:
                st.write('You are **Underweight**')
            elif prediction == 1:
                st.write('You are **Healthy weight**')
            elif prediction == 2:
                st.write('You are **Overweight**')
            else:
                st.write('You are **Obese**')