import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# Define the MLP model
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.relu1 = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu1(x)
        return x

# Generate training data
num_samples = 100
x_train = torch.rand(num_samples, 1) * 10  # Random values between 0 and 10
y_train = 3 * x_train + 7 + torch.randn(num_samples, 1) * 2  # y = 3x + 7 + noise

# Define model, loss, and optimizer
input_size = 1
hidden_size = 10
output_size = 1
model = MLP(input_size, hidden_size, output_size)
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Training loop
epochs = 1000
for epoch in range(epochs):
    # Forward pass
    outputs = model(x_train)
    loss = criterion(outputs, y_train)

    # Backward pass and optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")

# Validation on training data
with torch.no_grad():
    predictions = model(x_train)
    validation_loss = criterion(predictions, y_train)
    print(f"Validation Loss on Training Data: {validation_loss.item():.4f}")

# Plot training points and predictions
with torch.no_grad():
    plt.figure(figsize=(8, 6))

    # Plot training data
    plt.scatter(x_train.numpy(), y_train.numpy(), color='blue', label='Training Data')

    # Plot predictions
    plt.scatter(x_train.numpy(), predictions.numpy(), color='red', label='Predictions')

    plt.title('Training Data and Predictions')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()

    # Save the plot as an image
    plt.savefig('output/training_predictions.png')
    plt.show()

