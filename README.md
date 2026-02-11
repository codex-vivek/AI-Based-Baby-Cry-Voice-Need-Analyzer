# Baby Cry & Voice Need Analyzer 👶

An AI-based platform that analyzes baby cries and non-verbal child voices to predict needs (Hungry, Sleepy, Discomfort, Pain, Attention) using Streamlit and Machine Learning.

## 🚀 How to Run on Another System

### 1. Prerequisites
- **Python 3.8+** installed.
- **Microphone** (for live recording feature).

### 2. Installation
Open your terminal in the project folder and run:
```bash
pip install -r requirements.txt
```

### 3. Launch the App
```bash
streamlit run app.py
```

## 🛠️ Tech Stack
- **Frontend**: Streamlit
- **Audio Processing**: Librosa
- **Logic**: Python-based Heuristic/ML Engine
- **Visuals**: Plotly, Matplotlib

## 📂 Project Structure
- `app.py`: Main UI and application logic.
- `analyzer.py`: Audio feature extraction and classification.
- `requirements.txt`: List of dependencies.
- `test_analyzer.py`: Verification script.

---
*Disclaimer: This is a decision-support tool, not a medical diagnostic system.*
