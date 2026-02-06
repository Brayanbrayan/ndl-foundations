import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# --- 1. The CNN Architecture (Equivalent to your ConvPool/FC Layers) ---

class CNNNetwork(nn.Module):
    """
    A PyTorch implementation of a simple LeNet-style Convolutional Network.
    Architecture: CONV -> ReLU -> POOL -> CONV -> ReLU -> POOL -> FC -> Softmax
    """
    def __init__(self):
        super(CNNNetwork, self).__init__()
        
        # 1st Convolutional Layer: 1 input channel (grayscale), 20 output channels, 5x5 kernel
        self.conv1 = nn.Conv2d(1, 20, kernel_size=5)
        
        # 2nd Convolutional Layer: 20 input channels, 40 output channels, 5x5 kernel
        self.conv2 = nn.Conv2d(20, 40, kernel_size=5)
        
        # Fully Connected Layer: The input size needs to be calculated (16 * 4 * 4 for this architecture)
        # Assuming MNIST size (28x28) and default pooling (2x2), the size is 40*4*4=640
        self.fc = nn.Linear(640, 10) # 10 output classes (digits 0-9)

    def forward(self, x):
        # Layer 1: Conv -> ReLU -> MaxPool
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        
        # Layer 2: Conv -> ReLU -> MaxPool
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        
        # Flatten the output for the Fully Connected Layer
        x = x.view(-1, 640) 
        
        # Layer 3: Fully Connected -> Softmax (log_softmax includes the activation and log for numerical stability)
        x = F.log_softmax(self.fc(x), dim=1)
        return x

# --- 2. The SGD Training Function (Equivalent to your SGD method) ---

def train_network(model, training_loader, test_loader, epochs, eta, lmbda=0.0):
    """
    Trains the network using SGD with Cross-Entropy Loss.
    Note: L2 regularization (weight decay) is added directly to the optimizer.
    """
    # Use Cross-Entropy Loss (combines Softmax and NLLLoss, common in PyTorch)
    criterion = nn.NLLLoss() 
    
    # Use SGD optimizer, incorporating L2 regularization via 'weight_decay' (lmbda)
    optimizer = optim.SGD(model.parameters(), lr=eta, weight_decay=lmbda)

    print("\nStarting training...")
    
    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train() # Set model to training mode
        for batch_idx, (data, target) in enumerate(training_loader):
            optimizer.zero_grad()   # Clear existing gradients
            output = model(data)    # Forward pass
            loss = criterion(output, target) # Calculate loss
            loss.backward()         # Backward pass (calculate gradients)
            optimizer.step()        # Update weights
        
        # Evaluation Phase (Test Data)
        model.eval() # Set model to evaluation mode
        test_loss = 0
        correct = 0
        with torch.no_grad(): # Disable gradient calculation during testing
            for data, target in test_loader:
                output = model(data)
                test_loss += criterion(output, target).item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= len(test_loader.dataset)
        accuracy = 100. * correct / len(test_loader.dataset)

        print(f'Epoch {epoch}: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)')
    
    print("\nTraining complete!")


# --- 3. Data Loading (Modern MNIST loader) ---

def load_data_loaders(mini_batch_size):
    # Transforms normalize data to the range expected by the network
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Download and load the datasets
    training_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_data = datasets.MNIST('./data', train=False, download=True, transform=transform)

    # Create DataLoaders (equivalent to your mini-batch creation)
    training_loader = DataLoader(training_data, batch_size=mini_batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=mini_batch_size, shuffle=False)
    
    return training_loader, test_loader