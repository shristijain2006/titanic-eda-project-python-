"""
==========================================================
 Exploratory Data Analysis (EDA) on Titanic Dataset
==========================================================
Project: EDA on a Public Dataset
Dataset: Titanic (Kaggle) - Predict survival based on passenger features
Libraries used: Pandas, NumPy, Matplotlib, Seaborn

Steps covered:
1. Data Collection
2. Data Cleaning
3. Exploratory Analysis (summary stats + visualizations + correlations)
4. Insights and Conclusions
==========================================================
"""

# ---------------------------------------------------------
# 0. IMPORT LIBRARIES
# ---------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Style settings for nicer plots
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)


# ---------------------------------------------------------
# 1. DATA COLLECTION
# ---------------------------------------------------------
# Seaborn has the titanic dataset built-in (downloads from the internet
# the first time you run this - make sure you're connected).
# Agar internet na chale to yeh CSV link se bhi load ho sakta hai:
# url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
# df = pd.read_csv(url)

df = sns.load_dataset("titanic")

print("Shape of dataset:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nColumn info:\n")
print(df.info())


# ---------------------------------------------------------
# 2. DATA CLEANING
# ---------------------------------------------------------
print("\n--- Missing values before cleaning ---")
print(df.isnull().sum())

# a) Handle missing values
# 'age' -> fill with median age (numeric, skewed columns should use median not mean)
df["age"] = df["age"].fillna(df["age"].median())

# 'embarked' -> fill with mode (most common port)
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

# 'deck' has too many missing values (>70%) -> drop the column
df = df.drop(columns=["deck"])

# drop duplicate columns not needed for analysis (redundant info)
df = df.drop(columns=["embark_town", "alive", "class", "who", "adult_male"], errors="ignore")

# b) Handle duplicates
duplicates = df.duplicated().sum()
print(f"\nDuplicate rows found: {duplicates}")
df = df.drop_duplicates()

# c) Handle outliers in 'fare' using IQR method
Q1 = df["fare"].quantile(0.25)
Q3 = df["fare"].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers_count = df[(df["fare"] < lower_bound) | (df["fare"] > upper_bound)].shape[0]
print(f"Outliers detected in 'fare': {outliers_count}")

# Cap outliers instead of deleting them (keeps sample size intact)
df["fare"] = np.where(df["fare"] > upper_bound, upper_bound, df["fare"])

print("\n--- Missing values after cleaning ---")
print(df.isnull().sum())


# ---------------------------------------------------------
# 3. EXPLORATORY ANALYSIS
# ---------------------------------------------------------

# 3a. Summary statistics
print("\n--- Summary Statistics (numeric columns) ---")
print(df.describe())

print("\n--- Summary Statistics (categorical columns) ---")
print(df.describe(include=["object", "category", "bool"]))

print("\nMean age:", df["age"].mean())
print("Median age:", df["age"].median())
print("Standard deviation of age:", df["age"].std())

# 3b. Visualizations

# Histogram - Age distribution
plt.figure()
sns.histplot(df["age"], bins=30, kde=True, color="steelblue")
plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("hist_age.png")
plt.close()

# Histogram - Fare distribution
plt.figure()
sns.histplot(df["fare"], bins=30, kde=True, color="darkorange")
plt.title("Fare Distribution of Passengers")
plt.xlabel("Fare")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("hist_fare.png")
plt.close()

# Box plot - Fare by Passenger Class
plt.figure()
sns.boxplot(x="pclass", y="fare", data=df, palette="Set2")
plt.title("Fare by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Fare")
plt.tight_layout()
plt.savefig("box_fare_by_class.png")
plt.close()

# Box plot - Age by Survival
plt.figure()
sns.boxplot(x="survived", y="age", data=df, palette="Set3")
plt.title("Age Distribution by Survival")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Age")
plt.tight_layout()
plt.savefig("box_age_by_survival.png")
plt.close()

# Scatter plot - Age vs Fare colored by survival
plt.figure()
sns.scatterplot(x="age", y="fare", hue="survived", data=df, palette="coolwarm", alpha=0.7)
plt.title("Age vs Fare (colored by Survival)")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.tight_layout()
plt.savefig("scatter_age_fare.png")
plt.close()

# Bar plot - Survival rate by gender
plt.figure()
sns.barplot(x="sex", y="survived", data=df, palette="pastel", errorbar=None)
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("bar_survival_by_gender.png")
plt.close()

# Bar plot - Survival rate by passenger class
plt.figure()
sns.barplot(x="pclass", y="survived", data=df, palette="muted", errorbar=None)
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("bar_survival_by_class.png")
plt.close()

# 3c. Correlation heatmap (numeric columns only)
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("heatmap_correlation.png")
plt.close()

print("\nAll plots saved as PNG files in the current folder.")


# ---------------------------------------------------------
# 4. INSIGHTS AND CONCLUSIONS
# ---------------------------------------------------------
survival_rate_overall = df["survived"].mean() * 100
survival_rate_female = df[df["sex"] == "female"]["survived"].mean() * 100
survival_rate_male = df[df["sex"] == "male"]["survived"].mean() * 100
survival_rate_class1 = df[df["pclass"] == 1]["survived"].mean() * 100
survival_rate_class3 = df[df["pclass"] == 3]["survived"].mean() * 100

print("\n========== KEY INSIGHTS ==========")
print(f"Overall survival rate: {survival_rate_overall:.2f}%")
print(f"Female survival rate: {survival_rate_female:.2f}%")
print(f"Male survival rate: {survival_rate_male:.2f}%")
print(f"1st Class survival rate: {survival_rate_class1:.2f}%")
print(f"3rd Class survival rate: {survival_rate_class3:.2f}%")
print("""
Conclusions:
1. Females had a much higher survival rate than males ('women and children first').
2. Passengers in 1st class survived at a much higher rate than 3rd class,
   suggesting wealth/class had a strong influence on survival chances.
3. Fare and Pclass are correlated - higher fares are linked to higher class tickets.
4. Age alone does not show a very strong direct correlation with survival,
   but younger passengers (children) had somewhat better survival odds.
""")