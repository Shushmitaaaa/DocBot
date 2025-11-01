import streamlit as st
import numpy as np
import joblib
import csv
from difflib import get_close_matches


# LOAD MODEL, ENCODER, AND FEATURE LIST

model = joblib.load("Random Forest_model.pkl")
le = joblib.load("label_encoder.pkl")
feature_list = joblib.load("feature_list.pkl")
symptoms_dict = {symptom: idx for idx, symptom in enumerate(feature_list)}


# LOAD SUPPORTING DATA (Descriptions, Severity, Precautions)
def getSeverityDict():
    d = {}
    with open('Symptom_severity.csv', encoding='utf-8') as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            key, val = row[0].strip().lower().replace(' ', '_'), row[1].strip()
            if key and val.isdigit():
                d[key] = int(val)
    return d

def getDescription():
    d = {}
    with open('symptom_Description.csv', encoding='utf-8') as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            key, val = row[0].strip().lower().replace(' ', '_'), row[1].strip()
            if key and val:
                d[key] = val
    return d

def getPrecautionDict():
    d = {}
    with open('symptom_precaution.csv', encoding='utf-8') as f:
        for row in csv.reader(f):
            if len(row) < 5:
                continue
            key = row[0].strip().lower().replace(' ', '_')
            vals = [x.strip() for x in row[1:5]]
            d[key] = vals
    return d

severityDictionary = getSeverityDict()
description_list = getDescription()
precautionDictionary = getPrecautionDict()


#  HELPER — FUZZY SYMPTOM RECOGNITION
def recognize_symptom(user_input):
    user_input = user_input.lower().replace(' ', '_')
    matches = get_close_matches(user_input, symptoms_dict.keys(), n=1, cutoff=0.6)
    return matches[0] if matches else None


# STREAMLIT UI
st.set_page_config(page_title="HealthCare Chatbot", page_icon="💊", layout="centered")

st.markdown(
    "<h2 style='text-align:center;'>HealthCare Chatbot</h2>"
    "<p style='text-align:center;'>An AI-powered assistant for preliminary health advice</p>",
    unsafe_allow_html=True
)

with st.form("chat_form"):
    name = st.text_input("👤 Your Name", "")
    symptom_input = st.text_input(" Enter a symptom you are experiencing", "")
    days = st.number_input("For how many days?", min_value=1, step=1, value=1)
    submitted = st.form_submit_button("Check Diagnosis")

if submitted:
    if not symptom_input or not name:
        st.warning(" Please enter both your name and symptom.")
    else:
        symptom = recognize_symptom(symptom_input)
        if not symptom:
            st.error(" Symptom not recognized. Try again with a simpler term.")
        else:
            st.success(f" Recognized symptom: {symptom.replace('_', ' ')}")

            # prepare input
            input_vector = np.zeros(len(symptoms_dict))
            input_vector[symptoms_dict[symptom]] = 1

            # predict
            encoded_pred = model.predict([input_vector])[0]
            prediction = le.inverse_transform([encoded_pred])[0]

            st.markdown(f"### You may have: **{prediction}**")

            # severity
            score = severityDictionary.get(symptom, 1) * days
            if score > 13:
                st.error("Your symptoms seem severe. Please consult a doctor.")
            else:
                st.info("It might not be serious, but you should still take precautions.")

            # description
            desc = description_list.get(prediction.lower().replace(' ', '_'), "No description available.")
            st.write("### Description")
            st.write(desc)

            # precautions
            st.write("### Recommended Precautions")
            precs = precautionDictionary.get(prediction.lower().replace(' ', '_'), [])
            if precs:
                for i, p in enumerate(precs, 1):
                    st.write(f"{i}) {p}")
            else:
                st.write("No specific precautions available.")

st.markdown("---")
st.caption("Made with ❤️ , for educational purposes only. Always consult a doctor for medical concerns.")
