import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind, chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score
# Load dataset
df = pd.read_csv("Future of Jobs Ai Dataset.csv")
print(df.head())
print("Shape:", df.shape)
print(df.info())

# Data Cleaning
df = df.dropna()
df = df.drop_duplicates()
print("Missing values after cleaning:\n", df.isnull().sum())
sns.set_style("darkgrid")
# Histogram
plt.figure(figsize=(6,4))
df['salary'].hist()
plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Count")
plt.show()
# Scatter Plot
plt.figure(figsize=(6,4))
plt.scatter(df['ai_risk_score'], df['salary'])
plt.title("AI Risk vs Salary")
plt.xlabel("AI Risk Score")
plt.ylabel("Salary")
plt.show()
# Heatmap
plt.figure(figsize=(8,5))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.show()
#---eda----
# Summary statistics
print(df.describe())
# Correlation
print(df.corr(numeric_only=True))
# Outlier detection
plt.figure(figsize=(6,4))
sns.boxplot(x=df['salary'])
plt.title("Outlier Detection (Salary)")
plt.show()
# T-test (compare two groups)
high_salary = df[df['salary'] > df['salary'].median()]['salary']
low_salary = df[df['salary'] <= df['salary'].median()]['salary']

t_stat, p_val = ttest_ind(high_salary, low_salary)
print("T-test p-value:", p_val)
# Chi-square test (categorical)
df['risk_cat'] = pd.cut(df['ai_risk_score'], bins=3)
df['jobs_cat'] = pd.cut(df['job_openings'], bins=3)

contingency_table = pd.crosstab(df['risk_cat'], df['jobs_cat'])
chi2, p, dof, expected = chi2_contingency(contingency_table)
print("Chi-square p-value:", p)

# Distribution plot
sns.histplot(df['salary'], kde=True)
plt.title("Salary Distribution with KDE")
plt.show()
# -------- Regression --------
X = df[['ai_risk_score', 'skill_demand_score', 'job_openings']]
y = df['salary']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
reg_model = LinearRegression()
reg_model.fit(X_train, y_train)

# Prediction
new_data = pd.DataFrame([[0.5, 80, 1000]],columns=['ai_risk_score', 'skill_demand_score', 'job_openings'])

prediction = reg_model.predict(new_data)
print("Predicted Salary:", prediction)

# Evaluation
y_pred = reg_model.predict(X_test)
print("MSE:", mean_squared_error(y_test, y_pred))

# -------- Classification --------
df['salary_category'] = (df['salary'] > df['salary'].median()).astype(int)

X_cls = df[['ai_risk_score', 'skill_demand_score', 'job_openings']]
y_cls = df['salary_category']

X_train, X_test, y_train, y_test = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

y_pred_cls = clf.predict(X_test)
print("Classification Accuracy:", accuracy_score(y_test, y_pred_cls))































