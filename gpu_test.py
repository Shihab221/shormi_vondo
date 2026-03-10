import torch

print("Torch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))
    print("CUDA Version Used by Torch:", torch.version.cuda)


import torch
import torch.nn as nn
import torch.optim as optim
import time

# -------- Settings --------
input_size = 1000
hidden_size = 2000
output_size = 10
samples = 20000
epochs = 5
batch_size = 256

# -------- Random Dataset --------
X = torch.randn(samples, input_size)
y = torch.randint(0, output_size, (samples,))

dataset = torch.utils.data.TensorDataset(X, y)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)

# -------- Simple Model --------
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.model(x)

# -------- Training Function --------
def train(device_name):
    device = torch.device(device_name)
    model = SimpleNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters())

    start_time = time.time()

    for epoch in range(epochs):
        for xb, yb in dataloader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

    end_time = time.time()
    elapsed = end_time - start_time
    print(f"{device_name.upper()} Training Time: {elapsed:.2f} seconds")


# -------- Run On CPU --------
train("cpu")

# -------- Run On GPU (if available) --------
if torch.cuda.is_available():
    train("cuda")
else:
    print("CUDA not available.")