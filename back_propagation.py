import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# -------------------------------
# Activation functions
# -------------------------------

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# -------------------------------
# Feedforward
# -------------------------------

def feedforward(X, weights_input_hidden, bias_hidden, weights_hidden_output, bias_output):
    hidden_input = np.dot(X, weights_input_hidden) + bias_hidden
    hidden_output = sigmoid(hidden_input)

    output_input = np.dot(hidden_output, weights_hidden_output) + bias_output
    output = sigmoid(output_input)

    return hidden_output, output

# -------------------------------
# Backpropagation
# -------------------------------

def backpropagate(X, y, hidden_output, output, 
                  weights_input_hidden, bias_hidden, 
                  weights_hidden_output, bias_output, 
                  learning_rate=0.01):

    # Calculate errors
    output_error = y - output
    output_delta = output_error * sigmoid_derivative(output)

    hidden_error = np.dot(output_delta, weights_hidden_output.T)
    hidden_delta = hidden_error * sigmoid_derivative(hidden_output)

    # Update weights and biases
    weights_hidden_output += np.dot(hidden_output.T, output_delta) * learning_rate
    bias_output += np.sum(output_delta, axis=0, keepdims=True) * learning_rate
    weights_input_hidden += np.dot(X.T, hidden_delta) * learning_rate
    bias_hidden += np.sum(hidden_delta, axis=0, keepdims=True) * learning_rate

    # Return updated parameters
    return weights_input_hidden, bias_hidden, weights_hidden_output, bias_output

# -------------------------------
# Training function
# -------------------------------

def train_network(X_train, y_train, input_size, hidden_size, output_size, epochs=1000, learning_rate=0.01):
    # Initialize weights and biases
    weights_input_hidden = np.random.rand(input_size, hidden_size) * 0.1
    weights_hidden_output = np.random.rand(hidden_size, output_size) * 0.1
    bias_hidden = np.random.rand(1, hidden_size) * 0.1
    bias_output = np.random.rand(1, output_size) * 0.1

    loss_history = []

    for epoch in range(epochs):
        # Forward pass
        hidden_output, output = feedforward(X_train, weights_input_hidden, bias_hidden, weights_hidden_output, bias_output)

        # Backpropagation
        weights_input_hidden, bias_hidden, weights_hidden_output, bias_output = backpropagate(
            X_train, y_train, hidden_output, output,
            weights_input_hidden, bias_hidden,
            weights_hidden_output, bias_output,
            learning_rate
        )

        # Calculate mean squared error loss
        loss = np.mean(np.square(y_train - output))
        loss_history.append(loss)

        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.6f}")

    # Plot the training loss
    plt.plot(range(epochs), loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Over Epochs')
    plt.show()

    # Return final weights and biases
    return weights_input_hidden, bias_hidden, weights_hidden_output, bias_output

# -------------------------------
# Prediction function
# -------------------------------

def predict(X, weights_input_hidden, bias_hidden, weights_hidden_output, bias_output):
    _, output = feedforward(X, weights_input_hidden, bias_hidden, weights_hidden_output, bias_output)
    return np.argmax(output, axis=1)

# -------------------------------
# Data loading and preprocessing
# -------------------------------

def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    y = pd.get_dummies(y).values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test

# -------------------------------
# Main execution
# -------------------------------

if __name__ == "__main__":
    file_path = "/home/cse-ai-05/Desktop/Maria/Iris.csv"

    X_train, X_test, y_train, y_test = load_and_preprocess_data(file_path)

    input_size = X_train.shape[1]
    hidden_size = 5
    output_size = y_train.shape[1]

    # Train the network
    w_ih, b_h, w_ho, b_o = train_network(X_train, y_train, input_size, hidden_size, output_size, epochs=1000, learning_rate=0.01)

    # Predict on test data
    y_pred = predict(X_test, w_ih, b_h, w_ho, b_o)
    y_test_classes = np.argmax(y_test, axis=1)

    acc = accuracy_score(y_test_classes, y_pred)
    print(f"Accuracy on test set: {acc * 100:.2f}%")
