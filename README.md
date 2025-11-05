# Online-Education-Platform-Usage-Analysis

import pandas as pd
import numpy as np

df = pd.read_csv('/mnt/data/edtech_usage.csv')

df = df.drop_duplicates()

df['hours_spent'] = pd.to_numeric(df['hours_spent'], errors='coerce')
df['assessments_completed'] = pd.to_numeric(df['assessments_completed'], errors='coerce')
df['score'] = pd.to_numeric(df['score'], errors='coerce')

q1 = df['hours_spent'].quantile(0.25)
q3 = df['hours_spent'].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

df_clean = df[(df['hours_spent'] >= lower) & (df['hours_spent'] <= upper)].copy()

print("CLEANED DATA (FIRST 5 ROWS):")
print(df_clean.head(), "\n")

print("Q1: MEAN HOURS SPENT BY COURSE:")
mean_hours_by_course = df_clean.groupby('course')['hours_spent'].mean().reset_index().sort_values('hours_spent', ascending=False)
print(mean_hours_by_course, "\n")

print("Q2: PERFORMANCE BASED ON ASSESSMENTS COMPLETED:")
performance = df_clean.groupby('assessments_completed')['score'].agg(['count','mean','median','std']).reset_index()
print(performance, "\n")

print("Q3: MISSING SCORE IMPUTATION:")
score_mean = df_clean['score'].mean()
df_clean['score_filled'] = df_clean['score'].fillna(score_mean)
print("Mean score used for filling:", score_mean)
print("Missing values filled:", df_clean['score'].isna().sum(), "\n")

print("Q4: CORRELATION BETWEEN HOURS SPENT & SCORE:")
corr_matrix = df_clean[['hours_spent', 'score_filled']].corr()
print(corr_matrix, "\n")


For BAR plot and Scatter Plot
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as snsplt

# Bar plot for mean hours spent per course
mean_hours = df_clean.groupby('course')['hours_spent'].mean().sort_values(ascending=False)
plt.figure(figsize=(6,4))
mean_hours.plot(kind='bar')
plt.title('Mean Hours Spent by Course')
plt.ylabel('Hours')
plt.savefig('q5_bar.png', bbox_inches='tight')
plt.close()

# Scatter plot for hours spent vs score
x = df_clean['hours_spent']
y = df_clean['score']
plt.figure(figsize=(6,4))
plt.scatter(x, y, alpha=0.6)
m, b = np.polyfit(x, y, 1)
plt.plot(np.linspace(x.min(), x.max(), 100), m*np.linspace(x.min(), x.max(), 100) + b, color='red')
plt.title('Hours Spent vs Score')
plt.xlabel('Hours Spent')
plt.ylabel('Score')
plt.savefig('q5_scatter.png', bbox_inches='tight')
plt.close()
