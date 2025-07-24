import streamlit as st
import os
import fitz  # PyMuPDF (optional for text-based PDFs)
from pdf2image import convert_from_bytes
import pytesseract
import tempfile
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import re
import joblib
def clean(text):
    cleanText = text.lower()
    cleanText = re.sub(r'@\S+', ' ', cleanText)  
    cleanText = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', cleanText)
    cleanText = re.sub(r'[^\x00-\x7f]', ' ', cleanText)  # ✅ درست کیا گیا
    cleanText = re.sub(r'\s+', ' ', cleanText)  # ✅ اس کا بھی regex درست کیا
    return cleanText
from sklearn.feature_extraction.text import HashingVectorizer

vectorizer = HashingVectorizer(n_features=1000, stop_words='english', alternate_sign=False)
# ✅ Add poppler path for OCR
os.environ["PATH"] += os.pathsep + r"C:\poppler\Library\bin"  # Update if needed

st.set_page_config(page_title="Resume screener by Ijtaba Hasan", layout="centered")

st.markdown("""
    <style>
        .main-title {
            text-align: center;
            color: #4CAF50;
            font-size: 40px;
            margin-bottom: 30px;
        }
        .upload-box {
            background-color: #f0f2f6;
            padding: 20px;
            border-radius: 10px;
            border: 2px dashed #4CAF50;
        }
        .textbox {
            background-color: #ffffff;
            border: 1px solid #cccccc;
            border-radius: 10px;
            padding: 20px;
            min-height: 300px;
            font-family: 'Courier New', monospace;
            font-size: 16px;
            overflow-y: auto;
            white-space: pre-wrap;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">Resume screener by Ijtaba Hasan</div>', unsafe_allow_html=True)

st.markdown('<div class="upload-box">📄 Upload a PDF Resume</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Upload Resume", type=["pdf"], label_visibility="collapsed")

def extract_text_from_image_pdf(file):
    try:
        images = convert_from_bytes(file.read(), dpi=300)
        text = ''
        for img in images:
            text += pytesseract.image_to_string(img)
        return text.strip()
    except Exception as e:
        st.error(f"❌ Error extracting text: {e}")
        return None

if uploaded_file is not None:
    with st.spinner("⏳ Extracting text from resume..."):
        extracted_text = extract_text_from_image_pdf(uploaded_file)
        myresume=clean(extracted_text)
        myresume=x = vectorizer.transform([myresume])
 
        loaded_model = joblib.load('text_classifier_model.pkl')



        predictions = loaded_model.predict(myresume)

        import pickle

        with open('label_encoder.pkl', 'rb') as f:
           le = pickle.load(f)
        original_label = le.inverse_transform([predictions])[0]
      
        if extracted_text:
            st.markdown('<h4 style="color:#4CAF50;">📝 Extracted Resume Text:</h4>', unsafe_allow_html=True)
            st.markdown(f'<div class="textbox">{extracted_text}</div>', unsafe_allow_html=True)
            st.markdown('<h4 style="color:#4CAF50;">📝 Predicted job:</h4>', unsafe_allow_html=True)
            st.markdown(f'<div class="textbox">{original_label}</div>', unsafe_allow_html=True)
        else:
            st.error("❌ Could not extract text. Make sure the resume is readable.")
