# %%
import numpy as np
import sklearn
from sklearn import datasets
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# %%
# Generate a toy dataset and plot it
np.random.seed(42)
X, y = sklearn.datasets.make_moons(200, noise=0.20)
plt.scatter(X[:,0], X[:,1], s=40, c=y, cmap=plt.cm.Spectral)
plt.show()

# %%
# Define helper functions

def predict(W, X):
    # Forward pass
    z_h1 = np.dot(X, W['W_input_h1']) + W['b_input_h1']
    a_h1 = np.tanh(z_h1)

    z_h2 = np.dot(a_h1, W['W_h1_h2']) + W['b_h1_h2']
    a_h2 = np.tanh(z_h2)
    output = np.dot(a_h2, W['W_h2_output']) + W['b_h2_output']

    probs = sigmoid(output)
    probs = probs.squeeze()

    predictions = np.zeros(probs.shape[0])
    predictions[probs > 0.5] = 1

    return predictions

# %%
def cross_entropy_loss(t_hat, t):
    return np.sum(-(t * np.log(t_hat) + (1 - t) * np.log(1 - t_hat)))

# %%
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# %%
def sigmoid_grad(x):
    return sigmoid(x) * (1 - sigmoid(x))

# %%
def tanh_grad(x):
    return 1 - np.tanh(x) ** 2

# %%
def plot_decision_boundary(W):
    # Set min and max values and give it some padding
    x_min, x_max = X[:, 0].min() - .5, X[:, 0].max() + .5
    y_min, y_max = X[:, 1].min() - .5, X[:, 1].max() + .5
    h = 0.01
    # Generate a grid of points with distance h between them
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    # Predict the function value for the whole gid
    Z = predict(W, np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    # Plot the contour and training examples
    plt.contourf(xx, yy, Z, cmap=plt.cm.Spectral)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Spectral)

# Create the model architecture
input_dim = 2
nodes_hidden_1 = 3
nodes_hidden_2 = 3
output_dim = 1

W = {
    'W_input_h1' : np.random.rand(input_dim, nodes_hidden_1),
    'W_input_h1' : np.random.rand(input_dim, nodes_hidden_1),
    'b_input_h1' : np.random.rand(nodes_hidden_1),

    'W_h1_h2' : np.random.rand(nodes_hidden_1, nodes_hidden_2),
    'b_h1_h2' : np.random.rand(nodes_hidden_2),

    'W_h2_output' : np.random.rand(nodes_hidden_2, output_dim),
    'b_h2_output' : np.random.rand(output_dim)
}

# Train using Gradient Descent

learning_rate = 0.01
no_epochs = 2000

for epoch in range(no_epochs):

    # Forward pass
    z_h1 = np.dot(X, W['W_input_h1']) + W['b_input_h1']
    a_h1 = np.tanh(z_h1)  # h(1)

    z_h2 = np.dot(a_h1, W['W_h1_h2']) + W['b_h1_h2']
    a_h2 = np.tanh(z_h2)  # h(2)
    output = np.dot(a_h2, W['W_h2_output']) + W['b_h2_output']

    probs = sigmoid(output)
    probs = probs.squeeze()

    # Backward Pass
    # ---------- make your implementation here -------------
    # output - h2
    dz_h2_output = (probs - y).reshape(-1,1)
    dW_h2_output = np.dot(a_h2.T, dz_h2_output)
    db_h2_output = np.sum(dz_h2_output, axis=0)
    
    # h2 - h1
    dz_h2 = np.dot(dz_h2_output, W['W_h2_output'].T) * tanh_grad(z_h2)
    dW_h1_h2 = np.dot(a_h1.T, dz_h2)
    db_h1_h2 = np.sum(dz_h2, axis=0)

    # h1 - input
    dz_h1 = np.dot(dz_h2, W['W_h1_h2'].T) * tanh_grad(z_h1)
    dW_input_h1 = np.dot(X.T, dz_h1)
    db_input_h1 = np.sum(dz_h1, axis=0)
    # -------------------------------------------------

    # Gradient Descent
    W['W_input_h1'] -= learning_rate * dW_input_h1
    W['b_input_h1'] -= learning_rate * db_input_h1

    W['W_h1_h2'] -= learning_rate * dW_h1_h2
    W['b_h1_h2'] -= learning_rate * db_h1_h2

    W['W_h2_output'] -= learning_rate * dW_h2_output
    W['b_h2_output'] -= learning_rate * db_h2_output

    loss = cross_entropy_loss(probs, y)

    if epoch % 100 == 0:
        print("Loss after epoch ", epoch, " : ", loss)

a_h1.shape

plot_decision_boundary(W)
plt.show()
# %%
