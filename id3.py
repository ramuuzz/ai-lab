import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

le=LabelEncoder()
df = pd.read_csv("Buy_Computer.csv")
print("Columns in dataset:", df.columns.tolist())
# Encode categorical variables (1,2,3 etc)
for col in df.columns:
    df[col] = le.fit_transform(df[col])
print("Encoded DataFrame head:\n", df.head())
X = df.drop("Buy_Computer", axis=1)
y = df["Buy_Computer"]
#if criterion is gini then gini index is used to split the data
clf = DecisionTreeClassifier(criterion="entropy")
clf.fit(X, y)

plt.figure(figsize=(12,8))
plot_tree(clf,
          feature_names=list(X.columns),
          class_names=["No","Yes"],
          filled=True,
          rounded=True,
          fontsize=10)
plt.show()
