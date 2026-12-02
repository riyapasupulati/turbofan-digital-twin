import torch
from torch import nn

class HealthPINN(nn.Module):
    """Scalar-time neural network with a hard H(0)=1 constraint."""
    def __init__(self, hidden_layers=(20,)):
        super().__init__()
        layers = []
        input_size = 1
        for width in hidden_layers:
            layers.extend([nn.Linear(input_size, width), nn.Tanh()])
            input_size = width
        layers.append(nn.Linear(input_size, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, tau):
        return 1.0 + tau * self.network(tau)
