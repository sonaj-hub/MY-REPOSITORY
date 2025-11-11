# Experiment 5 - Support Vector Machine (SVM) for Classification

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 2: Load dataset
# Using sklearn's built-in Iris dataset
iris = datasets.load_iris()
X = iris.data[:, :2]   # Use only first two features for easy visualization
y = iris.target

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Create and train SVM model
model = SVC(kernel='linear', C=1.0)   # You can change kernel to 'rbf' or 'poly'
model.fit(X_train, y_train)

# Step 5: Make predictions
y_pred = model.predict(X_test)

# Step 6: Evaluate model
print("=== Model Evaluation ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 7: Visualize Decision Boundary
def plot_svm_decision_boundary(X, y, model):
    plt.figure(figsize=(7,5))
    
    # Plot points
    plt.scatter(X[:,0], X[:,1], c=y, cmap='coolwarm', s=30)
    
    # Create grid to evaluate model
    ax = plt.gca()
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    
    xx = np.linspace(xlim[0], xlim[1], 30)
    yy = np.linspace(ylim[0], ylim[1], 30)
    YY, XX = np.meshgrid(yy, xx)
    xy = np.vstack([XX.ravel(), YY.ravel()]).T
    Z = model.decision_function(xy).reshape(XX.shape)
    
    # Plot decision boundary and margins
    ax.contour(XX, YY, Z, colors='k', levels=[-1, 0, 1],
               alpha=0.8, linestyles=['--', '-', '--'])
    
    # Highlight support vectors
    ax.scatter(model.support_vectors_[:, 0],
               model.support_vectors_[:, 1],
               s=100, linewidth=1, facecolors='none', edgecolors='k')
    
    plt.title("SVM Decision Boundary and Support Vectors")
    plt.xlabel("Sepal Length")
    plt.ylabel("Sepal Width")
    plt.show()

plot_svm_decision_boundary(X, y, model)
