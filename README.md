# 🩸 Diabetes Prediction System

A machine learning system that predicts whether a person has diabetes based on health-related features. Built with a **Random Forest Classifier**, the project follows a complete, production-style ML workflow — from raw data to a working prediction system — and is fully documented, step by step, inside a single Jupyter Notebook.

---

## 📌 Project Overview

Diabetes is a widespread chronic condition, and early prediction can help enable timely intervention and better health outcomes. This project uses a large-scale **Diabetes Prediction Dataset** to build a binary classification model that predicts whether a patient has diabetes based on demographic and clinical features such as age, BMI, blood glucose level, and HbA1c level.

The notebook walks through the entire data science lifecycle:

- Data loading & inspection
- Exploratory Data Analysis (EDA)
- Data cleaning (duplicates, missing values)
- Data visualization
- Correlation analysis
- Label encoding of categorical features
- Model training (Random Forest Classifier)
- Model evaluation
- A working prediction system for new patient data

---

## 🎯 Key Results

| Metric | Score |
|---|---|
| Training Accuracy | **99.9%** |
| Testing Accuracy | **97.0%** |
| Dataset Size (original) | 100,000 rows × 9 columns |
| Dataset Size (after removing duplicates) | 96,146 rows × 9 columns |
| Train / Test Split | 80,000 / 20,000 (80/20, stratified) |

The target variable is **imbalanced** — 87,664 non-diabetic vs. 8,482 diabetic cases — which is explicitly identified and accounted for during EDA using stratified train-test splitting.

---

## 🗂️ Dataset

- **Source:** Diabetes Prediction Dataset (Kaggle)
- **Rows:** 100,000 (original), reduced after duplicate removal
- **Columns:** 9 (8 features + 1 target)
- **Target (`diabetes`):**
  - `1` → Has Diabetes
  - `0` → Healthy

**Features include:**
- `gender` – Patient's gender (label-encoded)
- `age` – Patient's age
- `hypertension` – Presence of hypertension (0/1)
- `heart_disease` – Presence of heart disease (0/1)
- `smoking_history` – Smoking history category (label-encoded)
- `bmi` – Body Mass Index
- `HbA1c_level` – Hemoglobin A1c level (average blood sugar over ~3 months)
- `blood_glucose_level` – Current blood glucose level

> ⚠️ Note: The dataset is not included in this repository. Update the file path in the notebook to point to your local copy of `diabetes_prediction_dataset.csv`.

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Data Handling:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** scikit-learn
  - `LabelEncoder`
  - `train_test_split`
  - `RandomForestClassifier`
  - `accuracy_score`, `confusion_matrix`, `classification_report`

---

## 🔄 Workflow

The notebook is organized into 18 clear, numbered steps:

1. **Import Libraries** – Load all required Python packages
2. **Load Dataset** – Read the CSV into a Pandas DataFrame
3. **Preview Dataset** – Inspect first and last rows
4. **Check Shape** – Confirm dataset dimensions
5. **Explore Structure** – Review data types and info
6. **Check Missing Values** – Confirm data completeness
7. **Statistical Summary** – Descriptive statistics
8. **Remove Duplicates** – Data cleaning
9. **Analyze Target Variable** – Class balance check (imbalanced dataset)
10. **Data Visualization** – Distributions of diabetes status, gender, smoking history, age, BMI, blood glucose, HbA1c, and diabetes-by-gender
11. **Correlation Analysis** – Feature relationships & heatmap
12. **Label Encoding** – Encode `gender` and `smoking_history` into numeric form
13. **Prepare Features & Target** – Split `X` and `Y`
14. **Train-Test Split** – 80/20 stratified split
15. **Model Training** – Random Forest Classifier
16. **Model Evaluation** – Accuracy, confusion matrix, classification report
17. **Prediction System** – Predict on new patient input
18. **Conclusion** – Summary of findings

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Run the Notebook

```bash
git clone https://github.com/<JoytuJyoti>/diabetes-prediction-system.git
cd diabetes-prediction-system
jupyter notebook diabetes-prediction-system.ipynb
```

### Example Prediction

The trained model can predict on new, unseen patient data:

```python
input_data = (
    1,     # gender (encoded)
    45,    # age
    0,     # hypertension
    0,     # heart_disease
    3,     # smoking_history (encoded)
    27.5,  # bmi
    5.8,   # HbA1c_level
    130    # blood_glucose_level
)

input_data = np.asarray(input_data)
input_data = input_data.reshape(1, -1)

prediction = model.predict(input_data)

print("The person has Diabetes" if prediction[0] == 1 else "The person does not have Diabetes")
```

---

## 📊 Visual Insights

The notebook includes visualizations for:
- Diabetes status distribution
- Gender distribution
- Smoking history distribution
- Age distribution
- BMI distribution
- Blood glucose level distribution
- HbA1c level distribution
- Diabetes distribution by gender
- Correlation heatmap of all features
- Confusion matrix of model predictions

---

## 🧠 Model Details

- **Algorithm:** Random Forest Classifier (`random_state=42`)
- **Why Random Forest?** It handles a mix of numerical and categorical (encoded) features well, captures non-linear relationships, is resistant to overfitting on large datasets, and provides strong out-of-the-box performance — making it well-suited for a large, mixed-feature health dataset like this one.
- **Preprocessing:** Categorical features (`gender`, `smoking_history`) are converted to numeric form using `LabelEncoder` before training.

---

## 📈 Future Improvements

- Address class imbalance further using techniques like SMOTE, class-weighting, or threshold tuning
- Experiment with additional models (XGBoost, LightGBM, Logistic Regression) for performance comparison
- Perform hyperparameter tuning (GridSearchCV / RandomizedSearchCV) on tree depth, number of estimators, etc.
- Add cross-validation for more robust evaluation
- Use One-Hot Encoding instead of Label Encoding for non-ordinal categorical features
- Deploy the model as a web app (Flask/Streamlit/FastAPI) for interactive predictions
- Add feature importance analysis to identify the strongest diabetes predictors

---

## 📝 Conclusion

The Random Forest Classifier was successfully trained to predict whether a person has diabetes based on health-related features. It achieved strong performance on both the training and testing datasets, demonstrating its effectiveness for diabetes prediction. This system can serve as a supportive, data-driven tool for early diabetes risk screening.

---

## 📄 License

This project is open-sourced for educational and research purposes. Feel free to use, modify, and build upon it.

---

## 🙋‍♂️ Author

Developed by **Joytu Mallik**
If you find this project useful, consider giving it a ⭐ on GitHub!
# Diabetes-Prediction-System
