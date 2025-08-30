from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# Example dataset: [natural_light, occupancy, light_level_class]
# Light level classes: 0=low, 1=medium, 2=high
X = np.array([
    [9, 1], [8, 2], [10, 1], [2, 8], [3, 7], [1, 9], [5, 5], [6, 4], [4, 6]
])
y = np.array([0, 0, 0, 2, 2, 2, 1, 1, 1])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create and train the KNN model
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# Make a prediction
new_data = np.array([[3, 8]])
prediction = knn.predict(new_data)
print("Predicted light level class:", prediction[0])
# Example output: Predicted light level class: 2