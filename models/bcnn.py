import torch
import torch.nn as nn
import torchbnn as bnn

class BayesianCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(BayesianCNN, self).__init__()
        
        # We use a simple CNN architecture converted to a Bayesian version
        # to estimate both mean predictions and uncertainty
        self.conv_layers = nn.Sequential(
            bnn.BayesConv2d(prior_mu=0, prior_sigma=0.1, in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            bnn.BayesConv2d(prior_mu=0, prior_sigma=0.1, in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            bnn.BayesConv2d(prior_mu=0, prior_sigma=0.1, in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            bnn.BayesLinear(prior_mu=0, prior_sigma=0.1, in_features=128 * 28 * 28, out_features=256),
            nn.ReLU(),
            bnn.BayesLinear(prior_mu=0, prior_sigma=0.1, in_features=256, out_features=num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x
