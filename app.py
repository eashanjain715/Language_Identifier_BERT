# LANGUAGE IDENTIFIER USING BERT 
from transformers import AutoTokenizer, BertForSequenceClassification
import torch
import numpy as np
from datasets import Dataset
import pandas as pd
import streamlit as st

model = BertForSequenceClassification.from_pretrained('./EashanLanguageModel')     # IMPORT THE MODEL THAT I HAVE FINE TUNED 
tokenizer = AutoTokenizer.from_pretrained('./EashanLanguageModel')   

model.eval()

full = {
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "sw": "Swahili",
    "tr": "Turkish",
    "ur": "Urdu",
    "vi": "Vietnamese"
}


id2lang = {
    0: 'de',
    1: 'en',
    2: 'es',
    3: 'fr',
    4: 'it',
    5: 'nl',
    6: 'pl',
    7: 'pt',
    8: 'sw',
    9: 'tr',
    10: 'ur',
    11: 'vi'}

def predict(text):
    inp = tokenizer(text ,return_tensors = 'pt' ,padding = True ,truncation = True ,max_length = 128)
    out = model(**inp)
    pred = torch.argmax(out.logits,dim=1).item()
    probs = torch.nn.functional.softmax(out.logits, dim=1)
    confidence = probs[0][pred].item()  
    return id2lang[pred],confidence

st.set_page_config(page_title="Language Identifier", layout="centered")
st.title("✍️ LANGUAGE IDENTIFIER")
st.text("Enter a sentence and let my BERT model detect the language!")

user_input = st.text_area("ENTER YOUR TEXT HERE", height=150)

if st.button("Detect Language"):
    result,conf = predict(user_input)
    st.success(f"The detected language is:   **{full[result].upper()}**!")
    st.success(f"Detected with confidence : {conf*100:.2f}%!")
