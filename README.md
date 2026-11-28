# 🛡️ CyberShield — AI-Powered Cyberbullying Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.54%2B-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.8%2B-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Macro F1](https://img.shields.io/badge/Macro_F1-83.01%25-success.svg)](#-model-benchmarks--performance)

**CyberShield** is an end-to-end Machine Learning and Natural Language Processing (NLP) system designed to detect, classify, and explain online harassment and cyberbullying in real-time. Built with a **Hybrid AI Architecture**, CyberShield pairs statistical text classification with contextual safety guardrails to minimize false positives on casual teasing and catch explicit violent coercion.

---

## 📌 Table of Contents

- [Features](#-key-features)
- [Dataset & Categories](#-dataset--classes)
- [Model Architecture & Benchmarks](#-model-benchmarks--performance)
- [Hybrid Safety Guardrails](#-hybrid-safety-guardrails)
- [Project Architecture](#-project-directory-structure)
- [Installation & Setup](#-installation--setup)
- [Running the Project](#-running-the-project)
- [Explainable AI (LIME)](#-explainable-ai-lime)
- [License & Acknowledgments](#-license)

---

## 🚀 Key Features

- **🌐 Interactive Streamlit Web Dashboard:** Modern, responsive UI with live predictions, probability breakdown bars, and real-time monitoring.
- **🧠 Explainable AI (LIME Integration):** Visual word-attribution explanations showing *why* a message was classified into a specific category.
- **📂 Batch File Detection:** Upload CSV datasets with hundreds of comments, process them asynchronously with progress indicators, and download full report exports.
- **📜 SQLite History Logging:** Automatically stores past predictions, confidence scores, and timestamps with full-text search and category filtering.
- **🛡️ Hybrid Safety Guardrails:** Mitigates common NLP false positives on polite greetings (*"hello i am..."*) and friendly teasing, while prioritizing instant detection for violent threats and blackmail.
- **💻 Interactive CLI Utility (`cyberml.py`):** Lightweight terminal interface with leak-free pipeline evaluation and ASCII probability distribution bars.

---

## 📊 Dataset & Classes

The model is trained and evaluated on **47,656 real-world social media posts**, categorized across **6 distinct classes**:

| Class | Description | Sample Signals |
| :--- | :--- | :--- |
| **`age`** | Harassment targeting age groups, elderly individuals, or school bullying. | Ageist slurs, high school bullying terms |
| **`ethnicity`** | Racist hate speech and xenophobic slurs against ethnic groups. | Racial slurs, xenophobic attacks |
| **`gender`** | Sexist harassment, misogyny, and sexualized degradation. | Sexist slurs, gendered insults |
| **`religion`** | Hate speech attacking religious beliefs, symbols, or faith groups. | Religious bigotry, faith-targeted attacks |
| **`other_cyberbullying`** | General cyberbullying, violent threats, coercion, and severe hostility not tied to identity. | Intimidation, blackmail, death threats |
| **`not_cyberbullying`** | Civil discussions, friendly teasing, constructive feedback, and everyday conversation. | Neutral comments, polite debate |

---

## 📈 Model Benchmarks & Performance

Three candidate algorithms were benchmarked on a stratified 80/20 train-test split using sublinear TF-IDF n-grams (1,2) with English stopwords and balanced class weighting:

| Model Architecture | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (Balanced) | **82.92%** | **83.57%** | **82.85%** | **83.01%** | 🏆 **Selected Best Model** |
| **Calibrated LinearSVM** | 82.43% | 82.75% | 82.35% | 82.43% | Strong Alternative |
| **Multinomial Naive Bayes** | 77.38% | 76.56% | 77.28% | 76.40% | Baseline |

---

## 🛡️ Hybrid Safety Guardrails

Pure statistical models often struggle with short text and contextual nuance. CyberShield incorporates production-grade domain guardrails:

1. **Harmless Conversational Guard:** Common salutations and introductions (*"hello i am [name]"*, *"good morning"*, *"how are you"*) are protected against baseline intercept bias and false flags.
2. **Violent Threat Detection:** Coercive blackmail, death threats, and physical violence (*"i will shoot if u dont delete it"*, *"delete this or i will..."*) bypass statistical ambiguity and trigger immediate maximum-priority flags.
3. **Ambiguity Damping:** Low-confidence (<55%) predictions on the broad `other_cyberbullying` catch-all class are safely mapped to neutral unless explicit hostile keywords are detected.

---

## 📁 Project Directory Structure

```plaintext
Cyber sec/
│
├── app.py                     # CyberShield Streamlit web application
├── cyberml.py                 # Standalone CLI training, evaluation & live tester
├── train.py                   # Automated model training and evaluation script
│
├── models/
│   ├── best_model.pkl         # Serialized production model pipeline (TF-IDF + Classifier)
│   └── metrics.json           # Model comparison benchmarks and metadata
│
├── reports/
│   ├── classification_report.csv  # Detailed per-class precision/recall/F1 metrics
│   └── confusion_matrix.png       # Confusion matrix visualization plot
│
├── database/
│   └── history.db             # SQLite local prediction audit database
│
├── cyber.csv                  # Primary labeled cyberbullying dataset (47k+ samples)
├── requirements.txt           # Python package dependencies
├── .gitignore                 # Git ignore rules for bytecode and environments
└── README.md                  # Project documentation
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/Cyber-sec.git
cd "Cyber sec"
```

### 2. Create and Activate Virtual Environment
```powershell
# Windows PowerShell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Project

### Option A: Launch the Web Dashboard (Streamlit)
```powershell
streamlit run app.py
```
> The dashboard will automatically open in your default browser at `http://localhost:8501`.

### Option B: Interactive Terminal Testing (CLI)
```powershell
python cyberml.py
```

### Option C: Retrain Models from Scratch
```powershell
python train.py
```

---

## 🧠 Explainable AI (LIME)

CyberShield features built-in **Local Interpretable Model-agnostic Explanations (LIME)**:
- Perturbs words in input sentences to compute the exact statistical contribution of each word.
- Visualizes feature attribution: **Green bars** indicate tokens driving the classification, while **Red bars** oppose it.
- Demystifies the "black box" of machine learning for end users and content moderators.

---

## 🛠️ Tech Stack

- **Core Language:** Python 3.10+
- **Machine Learning & NLP:** Scikit-Learn, NumPy, Pandas, Joblib
- **Explainability:** LIME (LimeTextExplainer)
- **Web UI & Charts:** Streamlit, Plotly Express, Plotly Graph Objects
- **Storage:** SQLite3

---

## 📄 License

This project is licensed under the [MIT License](LICENSE) — feel free to use, modify, and distribute for academic and open-source purposes.
