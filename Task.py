import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
data = pd.read_csv("Titanic-Dataset.csv")
print("=== Step 1: Dataset Overview ===")
print("Shape:", data.shape)
print("Missing values before imputation:\n", data.isnull().sum())

df_mean = data.copy()
df_mean["Age"] = df_mean["Age"].fillna(df_mean["Age"].mean())
print("\n=== Step 2: Mean Imputation (Age) ===")
print("Missing Age values after imputation:", df_mean["Age"].isnull().sum())

# Fill missing Embarked values with the mode before encoding
df_encoded = df_mean.copy()
df_encoded["Embarked"] = df_encoded["Embarked"].fillna(df_encoded["Embarked"].mode()[0])

# Binary encoding for Sex and one-hot encoding for Embarked
df_encoded["Sex"] = df_encoded["Sex"].map({"male": 0, "female": 1})
df_encoded = pd.get_dummies(df_encoded, columns=["Embarked"], drop_first=True, dtype=int)
print("\n=== Step 3: Categorical Encoding (Sex, Embarked) ===")
print(df_encoded[["Sex", "Embarked_Q", "Embarked_S"]].head())

# Standardize numerical features (Z-score: mean=0, std=1)
num_cols = ["Age", "SibSp", "Parch", "Fare"]
df_scaled = df_encoded.copy()
df_scaled[num_cols] = (df_scaled[num_cols] - df_scaled[num_cols].mean()) / df_scaled[num_cols].std(ddof=0)
print("\n=== Step 4: Standardized Numerical Features Summary ===")
print(df_scaled[num_cols].describe().round(4))


# Remove outliers using the IQR method
Q1 = df_scaled[num_cols].quantile(0.25)
Q3 = df_scaled[num_cols].quantile(0.75)
IQR = Q3 - Q1
outlier_mask = ((df_scaled[num_cols] < (Q1 - 1.5 * IQR)) | (df_scaled[num_cols] > (Q3 + 1.5 * IQR))).any(axis=1)
df_clean = df_scaled[~outlier_mask].copy()
print("\n=== Step 5: Outlier Removal (IQR) ===")
print(f"Rows before: {len(df_scaled)} | Rows after: {len(df_clean)} | Removed: {outlier_mask.sum()}")


# Visualize outliers before and after removal using boxplots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(data=df_scaled[num_cols], ax=axes[0])
axes[0].set_title("Before Outlier Removal")
axes[0].set_ylabel("Standardized Value")

sns.boxplot(data=df_clean[num_cols], ax=axes[1])
axes[1].set_title("After Outlier Removal (IQR)")
axes[1].set_ylabel("Standardized Value")

plt.tight_layout()
plt.savefig("outliers_boxplot.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n=== Step 6: Boxplot Visualization ===")
print("Saved outlier boxplot to 'outliers_boxplot.png'")

# Interview / Theory Q&A
print("\n1. Different types of missing data: MCAR (Missing Completely at Random), MAR (Missing at Random), and MNAR (Missing Not at Random).")
print("2. Handling categorical variables: Impute missing values (e.g., with mode) and encode categories into numbers using Label/Ordinal Encoding, One-Hot Encoding, or Frequency/Target Encoding.")
print("3. Normalization vs Standardization: Normalization (Min-Max) scales values to [0, 1]; Standardization (Z-score) transforms data to have mean 0 and standard deviation 1.")
print("4. Detecting outliers: Visually with boxplots/scatter plots, statistically with IQR (outside Q1 - 1.5*IQR to Q3 + 1.5*IQR) or Z-score (|z| > 3), or via algorithms like Isolation Forest.")
print("5. Why preprocessing is important in ML: Real-world data contains missing values, text categories, different scales, and outliers; preprocessing cleans and formats data so models converge faster and perform better.")
print("6. One-Hot vs Label Encoding: Label encoding assigns integers (0, 1, 2...) suited for ordinal categories, while One-Hot encoding creates separate 0/1 columns per category without implying order for nominal data.")
print("7. Handling data imbalance: Use oversampling (e.g., SMOTE), undersampling, class weights (class_weight='balanced'), threshold tuning, and evaluation metrics like F1-score or PR-AUC instead of accuracy.")
print("8. Can preprocessing affect model accuracy?: Yes—proper imputation, scaling, encoding, and outlier handling improve accuracy and convergence, whereas data leakage or poor choices can hurt performance.")
