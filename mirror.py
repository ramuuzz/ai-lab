import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("Buy_Computer.csv")
print("Columns in dataset:", df.columns.tolist())

# Encode categorical variables (1,2,3 etc)
df_encoded = df.apply(lambda col: pd.factorize(col)[0])
X = df_encoded.drop("Buy_Computer", axis=1)
y = df_encoded["Buy_Computer"]

clf = DecisionTreeClassifier(criterion="entropy")
clf.fit(X, y)

def mirror_tree(clf):
    """Create a mirrored version of the decision tree classifier"""
    # Create a new classifier with the same parameters
    mirrored_clf = DecisionTreeClassifier(criterion="entropy")
    # Fit it with the same data
    mirrored_clf.fit(X, y)
    
    # Copy the tree structure
    for i in range(clf.tree_.node_count):
        mirrored_clf.tree_.feature[i] = clf.tree_.feature[i]
        mirrored_clf.tree_.threshold[i] = clf.tree_.threshold[i]
        mirrored_clf.tree_.value[i] = clf.tree_.value[i]
        
        # Swap left and right children
        if clf.tree_.children_left[i] != -1:  # if not a leaf node
            mirrored_clf.tree_.children_left[i] = clf.tree_.children_right[i]
            mirrored_clf.tree_.children_right[i] = clf.tree_.children_left[i]
    
    return mirrored_clf

# Plot original tree
plt.figure(figsize=(15, 8))
plt.subplot(1, 2, 1)
plot_tree(clf,
          feature_names=list(X.columns),
          class_names=["No", "Yes"],
          filled=True,
          rounded=True,
          fontsize=10)
plt.title("Original Decision Tree", fontsize=14, fontweight='bold')

# Create mirror image
mirrored_clf = mirror_tree(clf)

# Plot mirrored tree
plt.subplot(1, 2, 2)
plot_tree(mirrored_clf,
          feature_names=list(X.columns),
          class_names=["No", "Yes"],
          filled=True,
          rounded=True,
          fontsize=10)
plt.title("Mirror Image Decision Tree", fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('decision_trees.png')  # Save the plot to a file
plt.close()
print("Decision trees plot saved as 'decision_trees.png'")