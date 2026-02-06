"""
main.py
~~~~~~~

Main script to train the neural network on MNIST data.
"""

import mnist_loader
import network

# Load the MNIST data
print("Loading MNIST data...")
training_data, validation_data, test_data = mnist_loader.load_data_wrapper()
print("Data loaded successfully!")
print(f"Training samples: {len(training_data)}")
print(f"Validation samples: {len(validation_data)}")
print(f"Test samples: {len(test_data)}")

# Create a network with:
# - 784 input neurons (28x28 pixels)
# - 30 hidden neurons
# - 10 output neurons (digits 0-9)
print("\nCreating neural network [784, 30, 10]...")
net = network.Network([784, 30, 10])

# Train the network using Stochastic Gradient Descent
# Parameters:
# - training_data: the training dataset
# - epochs: 30 (number of times to go through entire dataset)
# - mini_batch_size: 10 (process 10 samples at a time)
# - eta: 3.0 (learning rate)
# - test_data: evaluate on test data after each epoch
print("\nStarting training...")
print("This may take a few minutes...\n")
net.SGD(training_data, 30, 10, 3.0, test_data=test_data)

print("\nTraining complete!")