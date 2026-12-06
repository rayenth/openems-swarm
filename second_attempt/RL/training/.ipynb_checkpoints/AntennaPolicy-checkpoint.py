import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from antenna_env import AntennaEnvironment
from simulation_bridge import Simulation_bridge

# 1. Define a simple PyTorch Actor Network
class AntennaPolicy(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(AntennaPolicy, self).__init__()
        self.fc1 = nn.Linear(state_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        # Output mean and standard deviation for continuous actions
        self.mean_layer = nn.Linear(64, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        mean = self.mean_layer(x)
        # Squash mean or apply scaling based on your action bounds if needed
        return mean