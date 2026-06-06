import torch
import torch.nn as nn

class BlackScholesPINN(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=64, output_dim=1, layers=4):
        super(BlackScholesPINN, self).__init__()
        
        # Array to hold all the layers
        net_layers = []
        
        # 1. Input Layer: Takes (S, t) -> hidden_dim
        net_layers.append(nn.Linear(input_dim, hidden_dim))
        net_layers.append(nn.Tanh())  # Crucial activation for PINNs
        
        # 2. Hidden Layers
        for _ in range(layers - 1):
            net_layers.append(nn.Linear(hidden_dim, hidden_dim))
            net_layers.append(nn.Tanh())
            
        # 3. Output Layer: hidden_dim -> V (Option Price)
        net_layers.append(nn.Linear(hidden_dim, output_dim))
        
        # Combine everything into a sequential module
        self.network = nn.Sequential(*net_layers)
        
    def forward(self, S, t):
        """
        Forward pass through the network.
        Inputs S and t are expected to be column vectors of shape (N, 1)
        """
        # Concatenate Stock Price (S) and Time (t) along the features dimension
        x = torch.cat([S, t], dim=1)
        return self.network(x)

if __name__ == "__main__":
    # Quick dimensions and sanity check
    model = BlackScholesPINN()
    
    # Simulate a batch of 5 random (S, t) pairs
    sample_S = torch.tensor([[100.0], [105.0], [110.0], [90.0], [95.0]], dtype=torch.float32)
    sample_t = torch.tensor([[0.0], [0.4], [0.5], [0.9], [1.0]], dtype=torch.float32)
    
    predictions = model(sample_S, sample_t)
    print("--- Neural Network Shape Verification ---")
    print(f"Input Stock Shapes: {sample_S.shape}")
    print(f"Output Predictions Shape: {predictions.shape}")
    print("Predictions:\n", predictions.detach().numpy())