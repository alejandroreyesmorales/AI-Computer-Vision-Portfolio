# Clinical Data Classification with PySpark

End-to-end Machine Learning pipeline using PySpark MLlib in local mode, developed entirely in VS Code. This project focuses on distributed data processing, feature engineering, and model tuning for tabular clinical data.

## Environment Setup

- Python 3.10+
- Java 17 (OpenJDK)
- PySpark installed via `conda` and `pip`
- Spark runs locally using all available CPU cores (`local[*]`)

### Note on Windows Compatibility
To ensure Spark uses the correct Python environment (and not the Windows Store alias), the following environment variables are set at the start of every script:
```python
import os
import sys
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
```
## Exploratory Data Analysis (EDA)

The dataset contains **569 patient records** with 30 numeric features and a binary target (`diagnosis`).

- **Class distribution:** 357 Benign (B) and 212 Malignant (M).
- **Feature types:** All features are `double` (continuous), and the target is `string`.
- **Data cleaning:** The original Kaggle CSV includes an empty column named `_c32` (or `Unnamed: 32`), which was dropped before analysis.
- **Key statistics:** The mean radius is ~14.13, with values ranging from 6.98 to 28.11.

![Diagnosis Distribution](images/diagnosis_distribution.png)

## Machine Learning Pipeline

The model is built using Spark MLlib's `Pipeline` API, which encapsulates the entire workflow:

1. **`StringIndexer`**: Converts the text labels (`B`/`M`) into numeric values (`0.0`/`1.0`).
2. **`VectorAssembler`**: Combines all 30 numerical features into a single `features` vector.
3. **`RandomForestClassifier`**: A Random Forest model with 100 trees.

### Results

- **Train/Test Split:** 80% / 20% (random seed = 42).
- **Evaluation Metric:** Area Under the ROC Curve (AUC).
- **AUC Score:** **0.9961** (99.61%)

The model shows excellent performance, correctly classifying the vast majority of cases in the test set.

## Model Optimization and Interpretability

To improve the baseline model, a **CrossValidator** was used alongside a **ParamGridBuilder** to perform hyperparameter tuning. 

- **Hyperparameters evaluated:** `numTrees` [50, 100] and `maxDepth` [5, 10].
- **Cross-Validation:** 3 folds.
- **Best Model Performance:** 
  - **AUC:** 0.9978
  - **Accuracy:** 97.67%

### Feature Importance
The Random Forest model revealed the most predictive features for distinguishing between benign and malignant tumors. The top predictors are all related to the "worst" (largest) measurements of the cell nuclei, which aligns with clinical oncological findings:

1. `radius_worst` (15.7%)
2. `area_worst` (15.0%)
3. `concave points_worst` (14.6%)
4. `perimeter_worst` (14.0%)

![Feature Importance](images/feature_importance.png)

## Conclusions and Future Work

This project successfully demonstrated how to build an end-to-end Machine Learning pipeline using PySpark. 
- The Random Forest model achieved an **AUC of 0.9978** and an **Accuracy of 97.67%**, proving the effectiveness of distributed feature engineering and hyperparameter tuning.
- Feature importance analysis revealed that the "worst" (largest) measurements of the cell nuclei are the strongest predictors of malignancy.

*Note: Model deployment and serving (e.g., via FastAPI) was intentionally left out of this project, as it is already extensively covered in Project 04 (AI Computer Vision MLOps).*