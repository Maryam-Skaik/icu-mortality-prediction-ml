# 🏥 ICU Mortality Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised-green)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)
![Models](https://img.shields.io/badge/Models-LogReg%20%7C%20RF%20%7C%20KNN-orange)

---

## 📌 Project Overview

This project focuses on predicting **mortality risk for ICU patients** using machine learning models.  
The main goal is to build a system that identifies **high-risk patients (mortality cases)** as early as possible.

Due to the medical context, the project prioritizes **recall for the minority class (mortality = 1)** over accuracy.

---

## 🎯 Problem Statement

Given ICU patient data, predict:

- `0` → Survival  
- `1` → Mortality risk  

This is a **binary classification problem with strong class imbalance**.

---

## 📊 Dataset Overview

- Total records: **15,000 patients**
- Features: **23 columns**
- No missing values
- Feature types:
  - Numerical (vitals, lab results, clinical scores)
  - Categorical (gender, admission type)
  - Binary (ventilation, vasopressor use, sepsis flag)

### Target Distribution
- Class 0 (Survived): ~77%
- Class 1 (Mortality): ~23%

---

## 🧹 Data Preprocessing

- Removed non-informative feature:
  - `patient_id`
- Encoded categorical variables using One-Hot Encoding:
  - `gender`
  - `admission_type`
- Applied feature scaling for distance-based models (KNN)
- Verified dataset quality:
  - No missing values
  - No invalid or unrealistic values

---

## 📈 Exploratory Data Analysis (EDA)

Key insights:

- Strong correlation among heart rate features (redundancy detected)
- Clinical severity scores (SOFA, APACHE) strongly linked to mortality
- Intervention variables (ventilation, vasopressors) highly predictive
- Raw vitals showed weaker linear relationships with target
- Dataset contains meaningful but non-linear patterns

---

## 🤖 Models Implemented

### 1. Logistic Regression
- Used as baseline model
- Applied class balancing (`class_weight='balanced'`)
- L1 regularization used for feature selection
- Provided interpretable results but limited performance

---

### 2. K-Nearest Neighbors (KNN)
- Tuned using cross-validation
- Best configuration:
  - n_neighbors = 3
  - Euclidean distance
- Performance limited due to:
  - high dimensionality
  - class imbalance sensitivity

---

### 3. Random Forest 🌲 (Final Model)
- Hyperparameter tuning using RandomizedSearchCV
- Final configuration:
  - class_weight = balanced
  - controlled depth and leaf size
  - optimized number of estimators
- Best overall model for this dataset

---

## ⚖️ Threshold Optimization (Random Forest)

To improve clinical usefulness, probability threshold tuning was applied:

| Threshold | Precision | Recall | F1 |
|----------|----------|--------|----|
| 0.5      | Low recall | High precision | Baseline |
| 0.4      | Balanced trade-off | **Best recall balance** | Best F1 |
| 0.3      | Very high recall | Low precision | Too many false alarms |

### Final Selected Threshold:
**0.4**

This threshold was chosen to maximize **mortality detection (recall)** while maintaining acceptable precision.

---

## 📊 Final Model Comparison

| Model               | Recall (Class 1) | Accuracy | F1 Score |
|--------------------|------------------|----------|----------|
| Logistic Regression | 0.61             | 0.59     | 0.41     |
| Random Forest 🌲    | **0.76**         | 0.71     | **0.42** |
| KNN                 | 0.18             | 0.72     | 0.23     |

---

## 🏆 Final Model Selection

The **Random Forest model with threshold tuning (0.4)** was selected as the final model.

### Reasons:
- Highest recall for mortality detection (0.76)
- Strong generalization performance
- Captures non-linear relationships effectively
- Robust to feature interactions and imbalance

---

## 🔍 Feature Importance (Random Forest)

Top predictive features:

- APACHE score
- SOFA score
- Comorbidity score
- Age
- Ventilation required
- Vasopressor usage
- SpO2 levels

These align strongly with real clinical severity indicators.

---

## 📌 Final Pipeline

```python
final_model = best_model
final_model.fit(X, y)
````

The final model is trained on the full dataset for deployment readiness.

---

## 🚀 Key Takeaways

* Medical datasets require focus on **recall rather than accuracy**
* Class imbalance significantly impacts model behavior
* Threshold tuning is critical for clinical decision systems
* Tree-based models outperform linear and distance-based models
* Feature importance aligns with medical domain knowledge

---

## 📁 Project Structure

```
├── data/
├── notebooks/
│   └── icu_mortality_prediction.ipynb
├── README.md
```

---

## 👩‍💻 Author

Maryam Skaik
Computer Science Graduate | Data Science & Machine Learning Enthusiast

---

## 📜 License

This project is for educational and research purposes only.
