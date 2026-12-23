# CreditWise – Loan Approval Prediction

CreditWise is a machine learning project that explores applicant and financial information to predict whether a loan application is likely to be approved. The project uses a loan approval dataset and compares classification models after data preprocessing, exploratory data analysis, encoding, feature scaling, and feature engineering.

## Project Objective

The main objective is to build and evaluate machine learning classification models that predict the `Loan_Approved` target (`Yes` or `No`) using applicant, income, credit, loan, and demographic-related features.

## Dataset

- **File:** `loan_approval_data.csv`
- **Records:** 1,000
- **Columns:** 20 (including `Applicant_ID` and the target column `Loan_Approved`)
- **Target:** `Loan_Approved`

The dataset contains fields such as:

- Applicant and co-applicant income
- Employment status and employer category
- Age, marital status, dependents, gender, and education level
- Credit score, existing loans, DTI ratio, and savings
- Collateral value, loan amount, and loan term
- Loan purpose and property area

> The dataset is included for project/learning use. Its values should not be treated as real lending records or used to make actual credit decisions.

## Technologies and Libraries

- Python
- Jupyter Notebook
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn

## Project Workflow

1. **Load the data** using Pandas and inspect its structure, summary statistics, and missing values.
2. **Handle missing values:** numerical columns are imputed using the mean, while categorical columns are imputed using the most frequent value.
3. **Exploratory Data Analysis (EDA):** examine the target distribution, categorical feature counts, income distributions, and relationships between selected numerical features and loan approval. Box plots are used to inspect possible outliers.
4. **Remove the identifier:** `Applicant_ID` is dropped because it is an applicant identifier rather than a useful predictive feature.
5. **Encode categorical data:**
   - `Education_Level` and `Loan_Approved` are transformed using `LabelEncoder`.
   - `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Gender`, and `Employer_Category` are one-hot encoded.
6. **Correlation analysis:** calculate and visualize correlations using a heatmap.
7. **Train-test split:** separate features and target with an 80:20 split and `random_state=42`.
8. **Feature scaling:** apply `StandardScaler`, fitting it on the training data and transforming both training and test data.
9. **Train and evaluate models:** Logistic Regression, K-Nearest Neighbors (KNN), and Gaussian Naive Bayes are evaluated.
10. **Feature engineering:** create squared features `DTI_Ratio_sq` and `Credit_Score_sq`, remove the original `DTI_Ratio` and `Credit_Score` columns in this experiment, and repeat model training and evaluation.

## Models and Results

The notebook reports the following metrics on the 20% test split. Results below are copied from the saved notebook outputs.

### Initial feature set

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 86.50% | 78.33% | 77.05% | 77.69% |
| K-Nearest Neighbors (KNN) | 76.00% | 62.75% | 52.46% | 57.14% |
| Gaussian Naive Bayes | 86.50% | 80.36% | 73.77% | 76.92% |

### After feature engineering

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 88.00% | 78.46% | 83.61% | 80.95% |
| K-Nearest Neighbors (KNN) | 78.50% | 67.31% | 57.38% | 61.95% |
| Gaussian Naive Bayes | 86.00% | 81.13% | 70.49% | 75.44% |

The notebook identifies **Gaussian Naive Bayes** as the best model based on precision in the initial experiment. After feature engineering, Gaussian Naive Bayes has the highest precision (81.13%), while Logistic Regression has the highest accuracy (88.00%), recall (83.61%), and F1-score (80.95%). The preferred model therefore depends on which evaluation metric matters most.

## Project Structure

Keep the notebook and CSV file in the same directory:

```text
CreditWise/
├── credit_wise.ipynb
├── loan_approval_data.csv
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Create and activate a virtual environment (optional)

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 4. Start Jupyter Notebook

```bash
jupyter notebook
```

Open `credit_wise.ipynb` and run the cells in order. Make sure `loan_approval_data.csv` is in the same directory as the notebook so that the CSV loading cell can find it.

## Evaluation Metrics

- **Accuracy:** proportion of all predictions that are correct.
- **Precision:** proportion of predicted approvals that are actually approved.
- **Recall:** proportion of actual approvals correctly identified.
- **F1-score:** harmonic mean of precision and recall.
- **Confusion matrix:** summarizes correct and incorrect predictions for each class.

## Limitations

- This is an educational machine learning project, not a production loan underwriting system.
- The notebook uses a single train-test split; results may vary with a different split or dataset.
- No deployed prediction interface or saved model artifact is included in the notebook.
- Model predictions can reflect patterns and biases in the training data. They should not be used as the sole basis for real financial decisions.

## Future Improvements

- Use cross-validation and hyperparameter tuning.
- Compare additional classification algorithms.
- Add ROC-AUC and precision-recall analysis.
- Use a Scikit-learn pipeline to keep preprocessing and model training together and reduce data-leakage risk.
- Save the selected model and build a simple interface for demonstration.

## Author

**Kritika Agarwal**

---

If you find this project useful, feel free to star the repository.
