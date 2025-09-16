# ==============================================================
# Data Analysis Lab Tutorial
# Covers: Parametric vs Non-parametric, Region-wise Plot,
# Normality Check, Box & Scatter, Skewness & Kurtosis
# ==============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.graphics.gofplots import qqplot

# For reproducibility
np.random.seed(42)

# ==============================================================
# 1. Parametric vs Non-parametric Tests
# ==============================================================

print("\n--- Parametric vs Non-parametric Test ---")

# Generate two groups
group1 = np.random.normal(loc=50, scale=10, size=100)  # normal distribution
group2 = np.random.normal(loc=55, scale=12, size=100)

# Parametric: t-test
t_stat, p_val = stats.ttest_ind(group1, group2)
print("T-test result -> statistic:", t_stat, ", p-value:", p_val)

# Non-parametric: Mann-Whitney
u_stat, p_val2 = stats.mannwhitneyu(group1, group2)
print("Mann-Whitney result -> statistic:", u_stat, ", p-value:", p_val2)

# ==============================================================
# 2. Region-wise Data Plot
# ==============================================================

print("\n--- Region-wise Data Plot ---")

data = pd.DataFrame({
    'Region': np.random.choice(['North', 'South', 'East', 'West'], 200),
    'Sales': np.random.randint(100, 1000, 200)
})

plt.figure(figsize=(8, 5))
sns.barplot(x="Region", y="Sales", data=data, estimator=np.mean, ci=None)
plt.title("Average Sales by Region")
plt.show()

# ==============================================================
# 3. Normal Distribution Check
# ==============================================================

print("\n--- Normality Check ---")

sample_data = np.random.normal(loc=0, scale=1, size=500)

# Histogram + KDE
plt.figure(figsize=(8, 5))
sns.histplot(sample_data, kde=True, bins=30)
plt.title("Histogram with KDE (Normal Data)")
plt.show()

# Q-Q plot
qqplot(sample_data, line='s')
plt.title("Q-Q Plot")
plt.show()

# Shapiro-Wilk Test
shapiro_stat, shapiro_p = stats.shapiro(sample_data)
print("Shapiro-Wilk Test -> statistic:", shapiro_stat, ", p-value:", shapiro_p)

# Anderson-Darling Test
anderson_result = stats.anderson(sample_data)
print("Anderson-Darling Test -> statistic:", anderson_result.statistic)
print("Critical Values:", anderson_result.critical_values)

# ==============================================================
# 4. Box Plot and Scatter Plot
# ==============================================================

print("\n--- Box Plot & Scatter Plot ---")

# Box plot by region
plt.figure(figsize=(6, 5))
sns.boxplot(x="Region", y="Sales", data=data)
plt.title("Box Plot of Sales by Region")
plt.show()

# Scatter plot with synthetic relation
x = np.random.normal(50, 10, 100)
y = 2 * x + np.random.normal(0, 10, 100)

plt.figure(figsize=(6, 5))
plt.scatter(x, y)
plt.title("Scatter Plot (X vs Y)")
plt.xlabel("X values")
plt.ylabel("Y values")
plt.show()

# ==============================================================
# 5. Skewness & Kurtosis
# ==============================================================

print("\n--- Skewness & Kurtosis ---")

data_skewed = stats.expon.rvs(size=500)  # right-skewed distribution

# Histogram
sns.histplot(data_skewed, kde=True, bins=30)
plt.title("Right-Skewed Distribution")
plt.show()

# Compute skewness & kurtosis
print("Skewness:", stats.skew(data_skewed))
print("Kurtosis:", stats.kurtosis(data_skewed))

# ==============================================================
# End of Script
# ==============================================================

print("\n✅ All tasks completed. Check the generated plots above.")
