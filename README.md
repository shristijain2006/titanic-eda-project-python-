# 🚢 Titanic Dataset - Exploratory Data Analysis (EDA)

This project performs an in-depth **Exploratory Data Analysis (EDA)** on the classic Titanic dataset to understand passenger demographics, uncover patterns, and identify the key factors that influenced survival during the disaster.

## 📌 Project Overview

- **Goal:** Clean the data, explore it visually, and draw meaningful insights about survival patterns.
- **Dataset:** [Titanic Dataset](https://www.kaggle.com/c/titanic) (loaded via Seaborn's built-in dataset)
- **Tools/Libraries:** Python, Pandas, NumPy, Matplotlib, Seaborn

## 🗂️ Project Structure

```
├── eda_titanic_project.py     # Main Python script (data cleaning + EDA + insights)
├── README.md                  # Project documentation
└── outputs/                   # Generated visualizations (PNG files)
    ├── hist_age.png
    ├── hist_fare.png
    ├── box_fare_by_class.png
    ├── box_age_by_survival.png
    ├── scatter_age_fare.png
    ├── bar_survival_by_gender.png
    ├── bar_survival_by_class.png
    └── heatmap_correlation.png
```

## 🧹 Steps Performed

1. **Data Collection** — Loaded the Titanic dataset using Seaborn.
2. **Data Cleaning**
   - Filled missing `age` values with the median.
   - Filled missing `embarked` values with the mode.
   - Dropped the `deck` column (over 70% missing values).
   - Removed duplicate rows.
   - Capped outliers in `fare` using the IQR method.
3. **Exploratory Analysis**
   - Summary statistics (mean, median, standard deviation).
   - Histograms for `age` and `fare` distributions.
   - Box plots for `fare` by passenger class and `age` by survival.
   - Scatter plot of `age` vs `fare` colored by survival.
   - Bar plots for survival rate by gender and passenger class.
   - Correlation heatmap of numeric features.
4. **Insights and Conclusions** — Summarized key survival trends.

## 📊 Key Insights

| Metric                     | Value   |
|-----------------------------|---------|
| Overall survival rate       | 41.29%  |
| Female survival rate        | 73.97%  |
| Male survival rate          | 21.53%  |
| 1st class survival rate     | 63.33%  |
| 3rd class survival rate     | 25.94%  |

**Conclusions:**
- Females had a much higher survival rate than males ("women and children first").
- Passengers in 1st class survived at a much higher rate than those in 3rd class, suggesting wealth/class strongly influenced survival chances.
- Fare and passenger class are correlated — higher fares are linked to higher class tickets.
- Age alone does not show a strong direct correlation with survival, but younger passengers (children) had somewhat better survival odds.

## ▶️ How to Run

1. Clone this repository:
   ```
   git clone https://github.com/your-username/titanic-eda-project.git
   cd titanic-eda-project
   ```
2. Install the required libraries:
   ```
   pip install pandas numpy matplotlib seaborn
   ```
3. Run the script:
   ```
   python eda_titanic_project.py
   ```
4. All visualizations will be saved as PNG files in the project folder.

## 🛠️ Skills Demonstrated

- Data cleaning and preprocessing
- Data visualization (histograms, scatter plots, box plots, heatmaps)
- Summary statistics
- Hypothesis generation from visual patterns
- Using Pandas, NumPy, Matplotlib, and Seaborn

## 📄 License

This project is open-source and available for learning purposes.
