
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==================================
# STEP 1: LOAD DATASET
# ==================================

df = pd.read_csv('Student Marks Analyzer/data/student_marks.csv')

print("Complete Dataset:")
print(df)

print("\nDataset Shape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# ==================================
# STEP 2: DATA CLEANING CHECK
# ==================================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

# ==================================
# STEP 3: TOTAL MARKS
# ==================================

subjects = ["Maths", "Physics", "Chemistry",
            "English", "Computer"]

marks = df[subjects].to_numpy()

# Using NumPy
total = np.sum(marks, axis=1)

df['Total_Marks'] = total

print("\nTotal Marks:")
print(df[['Name', 'Total_Marks']])

# ==================================
# STEP 4: AVERAGE & PERCENTAGE
# ==================================

df['Avg'] = np.mean(marks, axis=1)

df['Percentage'] = (df['Total_Marks'] / 500) * 100

print("\nAverage and Percentage:")
print(df[['Name', 'Avg', 'Percentage']])

# ==================================
# STEP 5: PASS / FAIL
# ==================================

df['Result'] = np.where(
    df[subjects].ge(40).all(axis=1),
    'Pass',
    'Fail'
)

print("\nStudent Results:")
print(df[['Name', 'Result']])

# ==================================
# STEP 6: CLASS ANALYSIS
# ==================================

class_avg = df['Percentage'].mean()

highest = df['Percentage'].max()

lowest = df['Percentage'].min()

topper = df.loc[df['Percentage'].idxmax()]

print("\nCLASS ANALYSIS")

print(f"Class Average Percentage: {class_avg:.2f}%")
print(f"Highest Percentage: {highest:.2f}%")
print(f"Lowest Percentage: {lowest:.2f}%")

print("\nTopper Student:")
print(topper[['Name', 'Total_Marks', 'Percentage']])

# Pass and Fail count
print("\nPass / Fail Count:")
print(df['Result'].value_counts())

# Subject-wise average
sub_avg = df[subjects].mean(axis=0)

print("\nSubject Wise Average:")
print(sub_avg)

# Top 5 Students
print("\nTop 5 Students:")
print(df.nlargest(5, 'Percentage')[['Name', 'Percentage']])

# ==================================
# STEP 7: DATA VISUALIZATION
# ==================================

# Graph 1: Student Total Marks
plt.figure(figsize=(10, 5))

plt.bar(df['Name'], df['Total_Marks'], color='red')

plt.title('Student Total Marks')
plt.xlabel('Student Name')
plt.ylabel('Total Marks')

plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('Student Marks Analyzer/charts/student_marks.png')
plt.show()


# Graph 2: Pass vs Fail
result_count = df['Result'].value_counts()

plt.figure(figsize=(6, 6))

plt.pie(
    result_count,
    labels=result_count.index,
    autopct='%1.1f%%'
)

plt.title('Pass vs Fail')
plt.savefig('Student Marks Analyzer/charts/pass_fail.png')
plt.show()


# Graph 3: Student Performance
plt.figure(figsize=(12, 6))

for subject in subjects:
    plt.plot(
        df['Name'],
        df[subject],
        marker='o',
        label=subject
    )

plt.title('Student Subject-wise Performance')
plt.xlabel('Student Name')
plt.ylabel('Marks')

plt.xticks(rotation=45)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('Student Marks Analyzer/charts/student_performance.png')
plt.show()


# Graph 4: Subject-wise Average
plt.figure(figsize=(8, 5))

plt.bar(sub_avg.index, sub_avg.values, color='green')

plt.title('Subject-wise Average Marks')
plt.xlabel('Subjects')
plt.ylabel('Average Marks')

plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('Student Marks Analyzer/charts/subject_average.png')
plt.show()


# ==================================
# STEP 8: SAVE FINAL REPORT
# ==================================

df.to_csv('reports/Student_Final_Report.csv', index=False)

print("\nFinal Report Saved Successfully!")
