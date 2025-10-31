import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

def plot_confusion_matrix(y_true, y_pred, classes):
    plt.figure()
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.savefig('confusion_matrix.png')
    plt.close()
    print("Confusion matrix plot saved as 'confusion_matrix.png'")

def plot_svm_decision_boundary(X, y, model):
    print("\nPlotting data:")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400),
                         np.linspace(y_min, y_max, 400))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    plt.xlabel("Sepal Length (cm)")
    plt.ylabel("Petal Length (cm)")
    plt.title("SVM Decision Boundary")
    plt.savefig('svm_decision_boundary.png')
    plt.close()
    print("SVM decision boundary plot saved as 'svm_decision_boundary.png'")

def svm_classifier(data_path):
    # Load dataset from CSV file
    data = pd.read_csv(data_path)

    # Drop the Id column and select features
    data = data.drop('Id', axis=1)
    
    # Select only two features for visualization purposes
    X = data[['SepalLengthCm', 'PetalLengthCm']].values  # using sepal length and petal length
    y = data['Species'].values  # target variable

    # Encode the target variable (if categorical)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Print data shape and first few rows for debugging
    print("Data shape:", X.shape)
    print("First few rows of X:")
    print(X[:5])
    print("\nUnique classes:", np.unique(y))

    # Split the data into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )

    # Create an SVM classifier with linear kernel
    svm = SVC(kernel='linear')

    # Train the classifier on the training data
    svm.fit(X_train, y_train)

    # Predict the labels for the test data
    y_pred = svm.predict(X_test)

    # Calculate and print the accuracy of the classifier
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy of the SVM classifier: {accuracy:.4f}")

    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, classes=le.classes_)

    # Plot decision boundary (using the training data for clearer boundaries)
    plot_svm_decision_boundary(X_train, y_train, svm)


if __name__ == "__main__":
    import os
    # Get the current directory and construct the full path to Iris.csv
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, "Iris.csv")
    
    svm_classifier(dataset_path)
