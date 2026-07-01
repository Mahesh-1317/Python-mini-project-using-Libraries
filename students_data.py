import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import csv
import os

np.random.seed(42)

data = {
    'name': np.random.choice(['Gangadhar','Bhupinder','Katappa','Mogembo','Gabbar','Shakha','Sambha','Thanos','Modi','Hidimba',
                'Putna','Surpankha','None'],25),

    'age': np.random.randint(18,24,25).astype(float),
    
    'city': np.random.choice(['Nusantara','Melbourne','Seoul','Manila','Bangkok','Hanoi','Beijing','Sydney','Canberra','None'],25),

    'math_marks': np.random.randint(30,100,25).astype(float),
    'chemistry_marks': np.random.randint(30,100,25).astype(float),
    'hindi_marks': np.random.randint(30,100,25).astype(float),
    'english_marks': np.random.randint(30,100,25).astype(float),
    'physics_marks': np.random.randint(30,100,25).astype(float)
}

df = pd.DataFrame(data)

df.loc[np.random.choice(df.index,5), 'name'] = np.nan
df.loc[np.random.choice(df.index,3), 'age'] = np.nan
df.loc[np.random.choice(df.index, 2), 'city'] = np.nan
df.loc[np.random.choice(df.index, 4), 'math_marks'] = np.nan
df.loc[np.random.choice(df.index, 2), 'chemistry_marks'] = np.nan
df.loc[np.random.choice(df.index, 3), 'english_marks'] = np.nan

# os.makedirs('ML mini project', exist_ok=True)
# df.to_csv('students_25.csv', index=False)
# df2 = pd.read_csv('students_25.csv')

base_dir = os.path.dirname(os.path.abspath(__file__))

students_csv = os.path.join(base_dir, "students_25.csv")
clean_csv = os.path.join(base_dir, "clean_stu_25.csv")

df.to_csv(students_csv, index=False)
df2 = pd.read_csv(students_csv)

print('Missing Values\n')
print(df2.isnull().sum())
print()


#   Handle Missing values

for col in df2.select_dtypes(include='number').columns:
    df2[col] = df2[col].fillna(df2[col].mean().round(2))

for col in df2.select_dtypes(include=['object','string']).columns:
    df2[col] = df2[col].fillna('Unknown')

df2.to_csv(clean_csv, index=False) 


#   Calculate Total Marks, Average and Grade of each student

subjects = [
    'math_marks',
    'chemistry_marks',
    'hindi_marks',
    'english_marks',
    'physics_marks'
]

df2['total_marks'] = df2[subjects].sum(axis=1)
df2['avg_marks'] = df2[subjects].mean(axis=1).round(2)


def grade(n):
    if n >= 90:
        return 'A+'
    elif n >= 80:
        return 'A'
    elif n >= 70:
        return 'B'
    elif n>= 60:
        return 'C'
    elif n >= 50:
        return 'D'
    elif n >= 40:
        return 'E'
    elif n >= 33:
        return 'F'
    else:
        return 'Fail!'
    
df2['Grade'] = df2['avg_marks'].apply(grade)
df2['Rank'] = df2['avg_marks'].rank(ascending=False, method='dense').astype(int)
print(df2[['name', 'total_marks', 'avg_marks', 'Grade', 'Rank']])
print()

#   Topper

print("----- STATISTICAL SUMMERY -----")
print()
topper = df2.loc[df2['total_marks'].idxmax()]
print(f'Topper: {topper}')
print()

#   Class Average

print('Subject wise average marks')
print(df2[subjects].mean().round(2))
print()

#   Failure Rate

total_stu = len(df2)
print(f'Total Students: {total_stu}')

fail_stu = (df2['Grade'] == 'Fail!').sum()
print(f'Fail Students: {fail_stu}')

failure_rate = (fail_stu / total_stu) * 100
print(f'Failure Rate: {failure_rate}%')
print()

#   City-Wise breakdown (city-wise average marks of each subject)

city_avg = df2.groupby('city')[subjects].mean().round(2)
print(city_avg)


#   Bar Chart - Students per City

colors = ['#2196F3','#4CAF50','#FF9800','#9C2780','#F44336']

city_count = df2['city'].value_counts()

plt.figure(figsize=(9,5))
bars = plt.bar(city_count.index,city_count.values,color=colors, edgecolor = 'white', linewidth=1.5)
plt.title('Students Enrolled per City')
plt.xlabel('City')
plt.ylabel('Number of Students')

for bar, val in zip(bars, city_count.values):
    plt.text(bar.get_x() + bar.get_width()/2,val + 0.1, str(val),ha='center',fontweight='bold')

plt.tight_layout()
plt.show()


#   Heatmap - city wise average marks

plt.figure(figsize=(10,6))
sns.heatmap(city_avg, annot=True, fmt='.1f', cmap='YlGnBu', linewidth=0.5)
plt.title('City-Wise Average Marks of Students')
plt.xlabel('Subjects')
plt.ylabel('City')
plt.tight_layout()
plt.show()


#   Pie Chart - grade distributiion

grade_count = df2['Grade'].value_counts()

plt.figure(figsize=(6,6))
plt.pie(grade_count.values, labels=grade_count.index, autopct='%1.1f%%', startangle=90, colors=sns.color_palette('Set2'))
plt.title('Grade Distribution')
plt.tight_layout()
plt.show()

#   Scatter Plot - relatiionsip btw Study hours and Average marks

#   Study Hours

df2['study_hours'] = (
    (df2['avg_marks'] / 100) *8
    + np.random.uniform(0.5,2.0,len(df2))
).clip(2,10).round(1)

#   Plot
plt.figure(figsize=(9,5))
plt.scatter(df2['study_hours'],df2['avg_marks'], color='royalblue', edgecolors='black', s=80, alpha=0.8)

plt.title('Study Hours vs Average Marks')
plt.xlabel('Study Hours/Day')
plt.ylabel('Average Marks')
plt.xlim(2, 10)
plt.ylim(30, 100)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


#   Line Chart - rank vs score

df2_rank = df2.sort_values('Rank')

plt.figure(figsize=(12,7))
plt.plot(df2_rank['Rank'],df2_rank['avg_marks'],marker='o',color='#4CAF50',linewidth=2,markersize=8)
plt.fill_between(df2_rank['Rank'],df2_rank['avg_marks'],alpha=0.15,color='#4CAF50')
plt.title('Rank vs Average Marks')
plt.xlabel('Rank')
plt.ylabel('Average Marks')

plt.xlim(1,25)
plt.ylim(0,100)
plt.xticks(range(1,26))
plt.yticks(range(0,100,10))

plt.grid(True,alpha=0.3)
plt.tight_layout()
plt.show()


#   Heatmap 2 - subjects correlation

plt.figure(figsize=(8,6))
sns.heatmap(df2[subjects].corr(),annot=True,fmt='.2f',cmap='coolwarm',linewidths=0.5,vmin=-1,vmax=1)
plt.title('Subject Correlation Heatmap')
plt.xlabel('Subjects')
plt.ylabel('Subjects')
plt.tight_layout()
plt.show()