import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Example dataset
# Inputs (X): [natural_light, occupancy]
# Outputs (y): [light_intensity] (0-100 scale)
X = np.array([
    [9, 1], [8, 2], [10, 1],
    [2, 8], [3, 7], [1, 9],
    [5, 5], [6, 4], [4, 6]
])
y = np.array([10, 15, 5, 80, 75, 90, 45, 40, 50])

# Define the neural network model
model = Sequential([
    Dense(16, activation='relu', input_shape=(2,)),
    Dense(16, activation='relu'),
    Dense(1, activation='linear')
])

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model (requires a larger dataset for real-world use)
model.fit(X, y, epochs=100, verbose=0)

# Make a prediction for new data
new_data = np.array([[3, 8]])
prediction = model.predict(new_data)
print(f"Predicted light intensity: {prediction[0][0]:.2f}")
# Example output: Predicted light intensity: 81.32