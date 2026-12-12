# Titanic Data Preprocessing (AI/ML Internship)

Data cleaning and preprocessing pipeline on `Titanic-Dataset.csv` implemented in `Task.py`.

## Steps Implemented

1. **Dataset Inspection**: Load `Titanic-Dataset.csv` (891 rows, 12 columns) and report missing values.
2. **Missing Value Imputation**: Fill missing `Age` values with the column mean and missing `Embarked` values with the mode.
3. **Categorical Encoding**: Map `Sex` (`male`: `0`, `female`: `1`) and one-hot encode `Embarked` (`Embarked_Q`, `Embarked_S`).
4. **Feature Standardization**: Apply Z-score standardization to `Age`, `SibSp`, `Parch`, and `Fare`.
5. **Outlier Detection & Removal**: Remove outliers using the IQR method (`1.5 * IQR`) and save before/after boxplots to `outliers_boxplot.png`.
6. **Theory Q&A**: Print concise answers to common ML preprocessing questions.

## Files

- `Task.py` — Main preprocessing and visualization script
- `Titanic-Dataset.csv` — Input dataset
- `outliers_boxplot.png` — Before/after IQR outlier boxplots
- `.gitignore` — Excludes `venv/`

## How to Run

```powershell
.\venv\Scripts\Activate.ps1
python Task.py
```
