import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torchbnn as bnn
from tqdm import tqdm
import os

from dataset import get_dataloaders
from models.bcnn import BayesianCNN
from models.baselines import get_resnet18, get_vgg16, get_mobilenet_v2

def train(model, model_type, train_loader, val_loader, epochs, device):
    criterion = nn.CrossEntropyLoss()
    
    # If Bayesian CNN, we need KL Divergence loss
    if model_type == 'bcnn':
        kl_loss = bnn.BKLLoss(reduction='mean', last_layer_only=False)
        kl_weight = 0.01
        
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            
            outputs = model(inputs)
            ce = criterion(outputs, targets)
            
            if model_type == 'bcnn':
                kl = kl_loss(model)
                loss = ce + kl_weight * kl
            else:
                loss = ce
                
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            pbar.set_postfix({'loss': loss.item(), 'acc': correct/total})
            
        print(f"Epoch {epoch+1} Train Acc: {100.*correct/total:.2f}% Loss: {train_loss/len(train_loader):.4f}")
        
        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
        print(f"Epoch {epoch+1} Val Acc: {100.*correct/total:.2f}% Loss: {val_loss/len(val_loader):.4f}")
        
    torch.save(model.state_dict(), f"{model_type}_squat_weights.pth")
    print(f"Model saved to {model_type}_squat_weights.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Squat Classification Models")
    parser.add_argument('--model', type=str, default='bcnn', choices=['bcnn', 'resnet18', 'vgg16', 'mobilenet_v2'])
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_loader, val_loader, classes = get_dataloaders(args.data_dir, args.batch_size)
    
    if train_loader is None:
        print("Please prepare data before training. Exiting placeholder script.")
        exit()
        
    if args.model == 'bcnn':
        model = BayesianCNN(num_classes=2).to(device)
    elif args.model == 'resnet18':
        model = get_resnet18(num_classes=2).to(device)
    elif args.model == 'vgg16':
        model = get_vgg16(num_classes=2).to(device)
    elif args.model == 'mobilenet_v2':
        model = get_mobilenet_v2(num_classes=2).to(device)
        
    train(model, args.model, train_loader, val_loader, args.epochs, device)
