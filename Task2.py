import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the dataset
df=pd.read_csv(r"train.csv")

# 2. Quick overview
# First 5 rows
print(df.head())

#Dataset info
print(df.info())

#Missing values
print(df.isnull().sum())

# 3. Data Cleaning

# Fill missing Age with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing embarked with mode
df['Embarked'].fillna(df['Embarked'].mode , inplace=True)

#Drop Cabin(too Many missing values)
df.drop(columns='Cabin', inplace=True)

#Verify missing values 
print(df.isnull().sum())

# 4. Exploratory Data Analysis (EDA)

#Survival count
sns.countplot(data=df, x='Survived')
plt.title('Survival Count')
plt.xlabel('Survived (0=No, 1= Yes)')
plt.ylabel('Count')
plt.show()

# Survival by Sex
sns.countplot(data=df , x='Sex', hue='Survived')
plt.title('Survival by Sex')
plt.show()

# Survival by Pclass
sns.countplot(data=df, x='Pclass', hue='Survived')
plt.title('Survival by Passenger Class')
plt.show()

# Age Distribution
sns.histplot(df['Age'], bins=30, kde=True)
plt.title('Age Distribution')
plt.show()

# Age vs Survival
sns.boxplot(data=df, x='Survived', y='Age')
plt.title('Age Distribution by Survival')
plt.show()

# 5. Summary Statistics
print(df.describe())
print(df.groupby('Sex') ['Survived'].mean())
print(df.groupby('Pclass')['Survived'].mean())
print(df.groupby('Embarked')['Survived'].mean())
