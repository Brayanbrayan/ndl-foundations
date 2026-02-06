"""
main_cnn.py
~~~~~~~~~~~

Main script to train the new Convolutional Neural Network (CNN).
"""
import cnn_network
import torch

# --- Hyperparameters ---
MINI_BATCH_SIZE = 10
EPOCHS = 15
LEARNING_RATE = 0.03
L2_LAMBDA = 0.0001 # Regularization parameter

def main():
    # 1. Load Data (now uses PyTorch DataLoaders)
    print("Loading MNIST data...")
    training_loader, test_loader = cnn_network.load_data_loaders(MINI_BATCH_SIZE)
    print("Data loaded successfully!")

    # 2. Create the CNN Network
    print("\nCreating Convolutional Neural Network (CNN)...")
    net = cnn_network.CNNNetwork()

    # 3. Train the Network using the improved SGD function
    cnn_network.train_network(
        model=net,
        training_loader=training_loader,
        test_loader=test_loader,
        epochs=EPOCHS,
        eta=LEARNING_RATE,
        lmbda=L2_LAMBDA
    )

if __name__ == '__main__':
    # Ensure you have PyTorch installed: pip install torch torchvision
    try:
        main()
    except Exception as e:
        print(f"\n--- An error occurred ---")
        print("Ensure PyTorch is installed: `pip install torch torchvision`")
        print(f"Error details: {e}")