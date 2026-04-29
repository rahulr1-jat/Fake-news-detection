# Fake News Detection System (NLP + ML + Streamlit)

A Fake News Detection system that classifies news text as *REAL* or *FAKE* using *TF-IDF* features and classical machine learning models. The project includes:
- A *single Jupyter Notebook* for training + evaluation (cross-validation, confusion matrices, ROC-AUC)
- A *Streamlit web app* for single-text prediction and batch CSV scoring

> Note: This system is a *text classifier*, not an evidence-based fact-checker. It predicts based on patterns learned from the training dataset.

---

## Features
- Text preprocessing (cleaning + normalization)
- TF-IDF (unigrams + bigrams)
- Models:
  - Logistic Regression
  - Random Forest
  - LinearSVC
  - Passive-Aggressive
- Evaluation:
  - 5-fold Stratified Cross-Validation
  - Accuracy + Classification Report
  - Confusion Matrix + ROC-AUC
- Deployment:
  - Streamlit UI for *Single Prediction*
  - Streamlit UI for *Batch CSV Prediction*
  - Downloadable prediction results

---

## Project Structure (recommended)

├── Fake_News_Detection_Single_Notebook.ipynb # training + evaluation notebook
├── app.py # Streamlit UI (inference)
├── requirements.txt

2) Download Dataset (Kaggle)

Dataset link:
https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification

Option A: Download manually (easy)
1. Open the Kaggle link
2. Click Download
3. Extract files into the data/ folder
Option B: Download via Kaggle API
1. Install Kaggle:
    pip install kaggle
2. Put your Kaggle API token at:
    Windows: C:\Users\<you>\.kaggle\kaggle.json
    macOS/Linux: ~/.kaggle/kaggle.json
3. Download:
kaggle datasets download -d saurabhshahane/fake-news-classification -p data/ --unzip

3) Run the Notebook (Training + Evaluation)

Open and run:

    Fake_News_Detection_Single_Notebook.ipynb

The notebook will:

    Load data
    Clean text + remove duplicates
    Train and evaluate LR/RF/LinearSVC/PA
    Produce confusion matrices + ROC curves
    Save best model(s) into models/ as .joblib

Ensure the notebook saves the final selected model to the models/ directory (the Streamlit app loads from there).

4) Run Streamlit App

From the project root:

    streamlit run app.py

Open the URL shown in terminal (usually):
http://localhost:8501
