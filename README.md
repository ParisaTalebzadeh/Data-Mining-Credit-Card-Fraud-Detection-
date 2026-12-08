Markdown
# 💳 Credit Card Fraud Detection

A machine learning project focused on detecting fraudulent credit card transactions using **Random Forest** and **XGBoost** classifiers, combined with data balancing techniques (**SMOTE + Tomek Links**) to handle severe class imbalance.

> **Course:** Data Mining (داده کاوی)  
> **University:** Shahid Chamran University of Ahvaz (دانشگاه شهید چمران اهواز)  
> **Instructor:** Dr. Samira Loimi (دکتر سمیرا لویمی)  
> **Authors:** Armita Safikhani (آرمیتا صفی‌خانی), Parisa Talebzadeh (پریسا طالب‌زاده)

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Dataset Description](#-dataset-description)
- [Project Workflow](#-project-workflow)
- [Handling Class Imbalance](#-handling-class-imbalance)
- [Model Evaluation & Results](#-model-evaluation--results)
- [Tech Stack & Libraries](#-tech-stack--libraries)
- [How to Run](#-how-to-run)

---

## 📖 Overview
Credit card fraud detection is a critical challenge for financial institutions and customers alike. Because fraudulent transactions represent a tiny fraction of total daily transactions, standard machine learning models tend to be biased toward the majority (legitimate) class.

This project explores Exploratory Data Analysis (EDA), data cleaning, feature scaling, resampling via **SMOTETomek**, and evaluates the performance of **Random Forest** and **XGBoost** before and after balancing the dataset.

---

## 📊 Dataset Description
The dataset contains transactions made by European cardholders over two days in September 2013 (`creditcard.csv`).

* **Total Records:** 284,807 transactions (283,726 after removing 1,081 duplicate rows)
* **Features (31 columns):**
  * `V1` – `V28`: Numerical features resulting from a **PCA** transformation (to protect user confidentiality).
  * `Time`: Seconds elapsed between each transaction and the first transaction in the dataset.
  * `Amount`: Transaction amount.
  * `Class`: Target variable (`1` for fraudulent transactions, `0` for genuine transactions).
* **Class Distribution (Highly Imbalanced):**
  * **Genuine (`0`):** 284,315 (~99.83%)
  * **Fraud (`1`):** 492 (~0.172%)

---

## ⚙️ Project Workflow
1. **Exploratory Data Analysis (EDA) & Visualization:**
   * Statistical summaries (`describe()`, `info()`).
   * Distribution plots (histograms/KDE) for PCA features, `Time`, and `Amount`.
   * Class imbalance visualization (Count plot & Pie chart), Scatter plot (`V1` vs `V2`), and Pearson Correlation Heatmap.
2. **Data Preprocessing:**
   * Checked for missing/null values (0 missing values found).
   * Removed **1,081** duplicate records (`keep='first'`).
   * Applied **StandardScaler** to normalize feature ranges (`Time` and `Amount`).
3. **Train-Test Split:**
   * Split features (`X`) and target (`y`) into training and testing sets.
4. **Baseline Modeling (Imbalanced Data):**
   * Trained **Random Forest Classifier** (`criterion='gini'`, `max_depth=10`, `min_samples_split=5`).
   * Trained **XGBoost Classifier**.
5. **Resampling & Remodeling:**
   * Applied **SMOTETomek** on a training subset to balance classes and remove overlapping boundary noise.
   * Re-trained both Random Forest and XGBoost on the balanced dataset and compared metrics.

---

## ⚖️ Handling Class Imbalance
To address the extreme class imbalance (`0.172%` fraud cases) without excessive computation time or class overlap:
* **SMOTE (Synthetic Minority Over-sampling Technique):** Generates synthetic samples for the minority class (`Class = 1`) based on nearest neighbors.
* **Tomek Links:** Cleans overlapping points between the majority and minority classes after oversampling, resulting in clearer decision boundaries.

---

## 📈 Model Evaluation & Results
Models were evaluated using **Precision**, **Recall**, **F1-Score**, **Confusion Matrix**, and **ROC-AUC Curve**:

| Model | Data State | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | Before SMOTE | 0.96 | 0.78 | 0.86 | 0.90 |
| **Random Forest** | After SMOTETomek | 0.85 | 0.72 | 0.78 | **0.93** |
| **XGBoost** | Before SMOTE | **0.97** | **0.81** | **0.88** | 0.88 |
| **XGBoost** | After SMOTETomek | 0.79 | 0.78 | 0.78 | 0.89 |

### Key Takeaways:
* **Before Resampling:** **XGBoost** achieved the highest F1-score (`0.88`) and Precision (`0.97`) for detecting fraudulent transactions.
* **After SMOTETomek:** Both models showed improved **ROC-AUC** scores (Random Forest reached `0.93`), though F1-scores slightly decreased due to synthetic noise/overfitting on the resampled subset—highlighting the importance of hyperparameter tuning when applying SMOTE.

---

## 🛠 Tech Stack & Libraries
* **Language:** Python 3
* **Data Manipulation:** `pandas`, `numpy`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Machine Learning & Resampling:** `scikit-learn`, `xgboost`, `imbalanced-learn` (`SMOTETomek`)

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/credit-card-fraud-detection.git](https://github.com/your-username/credit-card-fraud-detection.git)
   cd credit-card-fraud-detection
Install required dependencies:

Bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn jupyter
Download the dataset:

Download creditcard.csv from Kaggle Credit Card Fraud Detection Dataset and place it in the root directory of the project.

Run the Jupyter Notebook:

Bash
jupyter notebook fraud_final_2.ipynb
