# 🏭 Industrial Machine Failure Prediction for Predictive Maintenance

### Applied Predictive Analysis – Project 17

**AI4I 2020 Dataset | Machine Learning | Classification + Regression**

\<p align="center">   \<a href="[https://ai4i-predictive-maintenance2.onrender.com/](https://ai4i-predictive-maintenance2.onrender.com/)">     \<img src="[https://img.shields.io/badge/Render-Live%20Application-46E3B7?logo=render&logoColor=white](https://img.shields.io/badge/Render-Live%20Application-46E3B7?logo=render\&logoColor=white)" alt="Render Deployment">   \</a>   \<a href="[https://github.com/Rohitraj-789/APA_PROJECT_05/actions/workflows/deploy-pages.yml](https://github.com/Rohitraj-789/APA_PROJECT_05/actions/workflows/deploy-pages.yml)">     \<img src="[https://github.com/Rohitraj-789/APA_PROJECT_05/actions/workflows/deploy-pages.yml/badge.svg](https://github.com/Rohitraj-789/APA_PROJECT_05/actions/workflows/deploy-pages.yml/badge.svg)" alt="GitHub Pages Deployment">   \</a>   \<a href="[https://github.com/Rohitraj-789/APA_PROJECT_05](https://github.com/Rohitraj-789/APA_PROJECT_05)">     \<img src="[https://img.shields.io/badge/GitHub-Repository-black?logo=github](https://img.shields.io/badge/GitHub-Repository-black?logo=github)" alt="GitHub Repository">   \</a>   \<img src="[https://img.shields.io/badge/Python-3.12-blue?logo=python](https://img.shields.io/badge/Python-3.12-blue?logo=python)" alt="Python">   \<img src="[https://img.shields.io/badge/Framework-Flask-lightgrey?logo=flask](https://img.shields.io/badge/Framework-Flask-lightgrey?logo=flask)" alt="Flask">   \<img src="[https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)" alt="Scikit-learn"> \</p>

---

## 🚀 Live Deployment

### Render – Full Application

**Launch the complete Flask-based predictive maintenance application:**

[🌐 Open AI4I Predictive Maintenance – Live Application](https://ai4i-predictive-maintenance2.onrender.com/)

### GitHub Pages – Frontend

[🚀 Launch Static Dashboard](https://rohitraj-789.github.io/APA_PROJECT_05/)

### Source Code

[📂 View GitHub Repository](https://github.com/Rohitraj-789/APA_PROJECT_05)

> **Note:** Render hosts the Flask application and backend functionality. GitHub Pages hosts the static frontend separately and does not execute the Python backend.

---

## 📌 Project Overview

Industrial machine failure can lead to production interruptions, increased maintenance expenses, equipment damage, and operational losses.

This project develops a Machine Learning-Based Predictive Maintenance System using the AI4I 2020 Predictive Maintenance Dataset.

The system analyzes industrial equipment parameters and predicts potential machine failures using multiple machine learning algorithms.

It provides an interactive dashboard for exploratory data analysis, model comparison, machine failure prediction, maintenance alert configuration, and prediction history.

The primary objective is to identify possible equipment failures before they occur and support data-driven maintenance decisions.

---

## ✨ Key Features

1. **Interactive EDA Dashboard**

   - Dataset overview and statistical summaries.
   - Machine failure distribution.
   - Failure rates by product type.
   - Failure mode analysis.
   - Feature correlation and distribution.

2. **Machine Learning Model Comparison**

   - Logistic Regression.
   - Decision Tree.
   - Random Forest.
   - Support Vector Machine (SVM).
   - Model performance comparison.

3. **Machine Failure Prediction**

   - Predict potential industrial machine failures.
   - Analyze equipment operating parameters.
   - Generate prediction results.

4. **Alert Threshold Configuration**

   - Configure maintenance alert thresholds.
   - Identify machines requiring attention.

5. **Prediction History**

   - Store prediction records.
   - View historical predictions.
   - Manage prediction history.

6. **Regression Analysis**

   - Remaining Useful Life (RUL) proxy estimation.

7. **Backend and Database Integration**

   - Flask REST API.
   - SQLite database.
   - Trained machine learning models.

---

## 🛠️ Technologies Used

| Category             | Technologies          |
| -------------------- | --------------------- |
| Programming Language | Python                |
| Backend Framework    | Flask                 |
| Frontend             | HTML, CSS, JavaScript |
| Data Analysis        | Pandas, NumPy         |
| Machine Learning     | Scikit-learn          |
| Model Storage        | Joblib                |
| Database             | SQLite                |
| Deployment           | Render                |
| Static Hosting       | GitHub Pages          |
| Version Control      | Git and GitHub        |

---

## 📊 Machine Learning Algorithms

The project implements the following classification algorithms:

| Algorithm              | Purpose                 |
| ---------------------- | ----------------------- |
| Logistic Regression    | Binary classification   |
| Decision Tree          | Classification          |
| Random Forest          | Ensemble classification |
| Support Vector Machine | Classification          |

Additional techniques include:

- Feature engineering.
- Class imbalance handling using class weights.
- Five-fold cross-validation.
- Model comparison.
- Classification threshold selection.
- Remaining Useful Life (RUL) proxy regression.

### Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- ROC Curve

---

## 📁 Project Structure

```text
APA_PROJECT_05/
│
├── backend/
│   ├── app.py
│   ├── db.py
│   ├── features.py
│   ├── generate_data.py
│   └── train.py
│
├── data/
│   ├── ai4i2020.csv
│   ├── maintenance.db
│   ├── metrics.json
│   └── model.joblib
│
├── frontend/
│   └── index.html
│
├── .github/
│   └── workflows/
│       └── deploy-pages.yml
│
├── README.md
├── requirements.txt
└── .gitignore
```

### Folder Description

| File / Folder                        | Description                            |
| ------------------------------------ | -------------------------------------- |
| `backend/app.py`                     | Flask application and REST API         |
| `backend/db.py`                      | Database initialization and operations |
| `backend/features.py`                | Feature engineering                    |
| `backend/generate_data.py`           | Dataset generation                     |
| `backend/train.py`                   | Model training and evaluation          |
| `data/ai4i2020.csv`                  | AI4I dataset                           |
| `data/maintenance.db`                | SQLite database                        |
| `data/metrics.json`                  | Model evaluation metrics               |
| `data/model.joblib`                  | Trained machine learning model         |
| `frontend/index.html`                | Interactive dashboard                  |
| `.github/workflows/deploy-pages.yml` | GitHub Pages deployment workflow       |
| `requirements.txt`                   | Python dependencies                    |

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Rohitraj-789/APA_PROJECT_05.git
```

### Step 2: Navigate to the Project Directory

```bash
cd APA_PROJECT_05
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
python backend/app.py
```

The first startup initializes the database and trains the machine learning models if required.

### Step 6: Open the Application

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## 🔗 API Endpoints

The Flask backend provides the following REST API endpoints:

| Method | Endpoint                     | Description                     |
| ------ | ---------------------------- | ------------------------------- |
| GET    | `/api/summary`               | Dataset summary                 |
| GET    | `/api/distribution?feature=` | Feature distribution            |
| GET    | `/api/metrics`               | Model evaluation metrics        |
| POST   | `/api/predict`               | Machine failure prediction      |
| GET    | `/api/history`               | Retrieve prediction history     |
| DELETE | `/api/history`               | Delete prediction history       |
| POST   | `/api/retrain`               | Retrain machine learning models |

---

## 📂 Dataset Information

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

**Source:** UCI Machine Learning Repository

[Download the AI4I 2020 Dataset](https://archive.ics.uci.edu/dataset/601)

The initial development dataset was regenerated from published AI4I failure rules because the original dataset was unavailable in the development environment.

It contains approximately:

- 10,000 records.
- Five failure modes.
- Approximately 4% failure records.

**Important:** The regenerated dataset is not the original AI4I 2020 dataset. Replace it with the original dataset before reporting final research results, model performance, or evaluation metrics.

For reliable academic evaluation, retrain the models using the original dataset.

---

## 🎯 Mapping to Project Requirements

| Project Requirement          | Implementation                 |
| ---------------------------- | ------------------------------ |
| Exploratory Data Analysis    | Interactive Dashboard          |
| Data Cleaning                | Database initialization        |
| Feature Engineering          | Engineered features            |
| Logistic Regression          | Classification                 |
| Decision Tree                | Classification                 |
| Random Forest                | Classification                 |
| SVM                          | Classification                 |
| Model Evaluation             | Precision, Recall, F1, ROC-AUC |
| Class Imbalance              | Class weights                  |
| Feature Importance           | Model evaluation               |
| Maintenance Alert Thresholds | Alert configuration            |
| Regression Analysis          | RUL proxy estimation           |
| Cross Validation             | Five-fold cross-validation     |
| Confusion Matrix             | Model evaluation               |
| ROC Curve                    | Model evaluation               |

---

## 🌐 Deployment Information

The application uses two deployment platforms:

**1. Render**

Hosts the Flask application, Python backend, machine learning functionality, and API endpoints.

Live URL: [https://ai4i-predictive-maintenance2.onrender.com/](https://ai4i-predictive-maintenance2.onrender.com/)

**2. GitHub Pages**

Hosts the static frontend through GitHub Actions.

Live URL: [https://rohitraj-789.github.io/APA_PROJECT_05/](https://rohitraj-789.github.io/APA_PROJECT_05/)

---

## 👨‍💻 Author

**Rohitraj-789**

GitHub: [https://github.com/Rohitraj-789](https://github.com/Rohitraj-789)

Project Repository: [APA_PROJECT_05](https://github.com/Rohitraj-789/APA_PROJECT_05)

---

## ⭐ Acknowledgements

- UCI Machine Learning Repository for the AI4I 2020 Predictive Maintenance Dataset.
- Python and Scikit-learn communities.
- Flask documentation and open-source contributors.

---

**If you find this project useful, consider giving the repository a ⭐ on GitHub!**
