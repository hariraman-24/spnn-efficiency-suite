import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
from tqdm import tqdm
import math
import logging
from typing import Dict, List, Tuple, Optional, Any

class PrunableLinear(nn.Module):
    """
    Custom Linear Layer with learnable gates for dynamic pruning.
    
    Higher λ increases sparsity. Temperature (temp) controls the 'hardness' 
    of the pruning gates during the training transformation.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True, init_gate_score: float = 0.0):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        
        nn.init.constant_(self.gate_scores, init_gate_score)

    def forward(self, x: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
        """Forward pass with dynamic gating."""
        gates = torch.sigmoid(self.gate_scores / temp)
        pruned_weight = self.weight * gates
        return F.linear(x, pruned_weight, self.bias)

    def get_gates(self, temp: float = 1.0) -> torch.Tensor:
        """Returns the actual gate values between 0 and 1."""
        return torch.sigmoid(self.gate_scores / temp)

    def to_standard_linear(self, threshold: float = 1e-2, temp: float = 0.5) -> nn.Linear:
        """Converts this prunable layer to a standard nn.Linear layer with permanently pruned weights."""
        gates = self.get_gates(temp)
        # Apply hard thresholding: weights whose gates are below threshold are zeroed
        binary_mask = (gates >= threshold).float()
        pruned_weight = self.weight.data * binary_mask
        
        layer = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None)
        layer.weight.data = pruned_weight
        if self.bias is not None:
            layer.bias.data = self.bias.data.clone()
        return layer

class ResPrunableBlock(nn.Module):
    """A Residual block using PrunableLinear layers."""
    def __init__(self, size, dropout=0.1):
        super(ResPrunableBlock, self).__init__()
        self.l1 = PrunableLinear(size, size)
        self.bn1 = nn.BatchNorm1d(size)
        self.l2 = PrunableLinear(size, size)
        self.bn2 = nn.BatchNorm1d(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, temp=1.0):
        residual = x
        out = self.bn1(F.relu(self.l1(x, temp)))
        out = self.dropout(out)
        out = self.bn2(self.l2(out, temp))
        return F.relu(out + residual)

class StandardResBlock(nn.Module):
    def __init__(self, l1, bn1, l2, bn2):
        super().__init__()
        self.l1, self.bn1, self.l2, self.bn2 = l1, bn1, l2, bn2
    def forward(self, x):
        res = x
        out = self.bn1(F.relu(self.l1(x)))
        out = self.bn2(self.l2(out))
        return F.relu(out + res)

class InferenceModel(nn.Module):
    def __init__(self, layers_list):
        super().__init__()
        self.features = nn.ModuleList(layers_list)
    def forward(self, x):
        x = x.view(x.size(0), -1)
        for layer in self.features:
            x = layer(x)
        return x

class DeepSelfPruningNet(nn.Module):
    """
    A Residual MLP architecture for CIFAR-10 image classification 
    using PrunableLinear layers throughout.
    """
    def __init__(self, input_dim=3072, hidden_dim=512, num_classes=10, num_blocks=2):
        super(DeepSelfPruningNet, self).__init__()
        
        # Initial projection
        self.fc_in = PrunableLinear(input_dim, hidden_dim)
        self.bn_in = nn.BatchNorm1d(hidden_dim)
        
        # Residual blocks
        self.blocks = nn.ModuleList([
            ResPrunableBlock(hidden_dim) for _ in range(num_blocks)
        ])
        
        # Classifier head
        self.fc_out = PrunableLinear(hidden_dim, num_classes)

    def forward(self, x, temp=1.0):
        x = x.view(x.size(0), -1) # Flatten
        x = self.bn_in(F.relu(self.fc_in(x, temp)))
        
        for block in self.blocks:
            x = block(x, temp)
            
        x = self.fc_out(x, temp)
        return x

    def get_sparsity_loss(self, temp=1.0):
        """Calculates the normalized L1 norm of all gates in the network."""
        total_sum = 0
        total_params = 0
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                gates = m.get_gates(temp)
                total_sum += torch.sum(torch.abs(gates))
                total_params += gates.numel()
        return total_sum / total_params if total_params > 0 else 0

    def get_sparsity_metrics(self, threshold: float = 1e-2, temp: float = 1.0) -> Tuple[float, int, int]:
        """Reports percentage of pruned weights (< threshold)."""
        total_weights = 0
        pruned_weights = 0
        
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                gates = m.get_gates(temp)
                total_weights += gates.numel()
                pruned_weights += torch.sum(gates < threshold).item()
        
        sparsity_level = (pruned_weights / total_weights) * 100 if total_weights > 0 else 0.0
        return sparsity_level, total_weights, pruned_weights

    def collapse_to_standard_model(self, threshold: float = 1e-2, temp: float = 0.5) -> nn.Module:
        """
        Collapses the self-pruning architecture into a standard PyTorch MLP 
        composed only of nn.Linear and nn.BatchNorm layers.
        
        This is ideal for efficient production inference.
        """
        layers = []
        
        # Static conversion for this specific architecture
        layers.append(self.fc_in.to_standard_linear(threshold, temp))
        layers.append(nn.ReLU())
        layers.append(self.bn_in)
        
        for block in self.blocks:
            s_block = StandardResBlock(
                block.l1.to_standard_linear(threshold, temp),
                block.bn1,
                block.l2.to_standard_linear(threshold, temp),
                block.bn2
            )
            layers.append(s_block)
            
        layers.append(self.fc_out.to_standard_linear(threshold, temp))
        
        return InferenceModel(layers)

def get_dataloaders(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    
    train_set = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, test_loader

def train_spnn(model, train_loader, test_loader, device, lmbda, epochs=20, lr=1e-3):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    history = {'train_loss': [], 'test_acc': [], 'sparsity': []}
    
    print(f"\nTraining SPNN with lambda={lmbda} for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        # Anneal temperature from 1.0 down to 0.5 for 'sharper' pruning
        temp = max(0.5, 1.0 - (epoch / epochs) * 0.5)
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Temp: {temp:.2f}]")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(images, temp)
            cls_loss = criterion(outputs, labels)
            
            # Sparsity Loss (L1 norm of gates)
            sparsity_loss = model.get_sparsity_loss(temp)
            
            total_loss = cls_loss + lmbda * sparsity_loss
            
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            pbar.set_postfix({'loss': total_loss.item()})
            
        scheduler.step()
        
        # Evaluation
        avg_loss = running_loss / len(train_loader)
        test_acc = evaluate_acc(model, test_loader, device, temp)
        sparsity, _, _ = model.get_sparsity_metrics(temp=temp)
        
        history['train_loss'].append(avg_loss)
        history['test_acc'].append(test_acc)
        history['sparsity'].append(sparsity)
        
        print(f"  Result: Loss={avg_loss:.4f}, Test Acc={test_acc:.2f}%, Sparsity={sparsity:.2f}%")
        
    return history

def evaluate_acc(model, test_loader, device, temp=1.0):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            try:
                outputs = model(images, temp)
            except TypeError:
                outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

def plot_gate_distribution(model, lmbda, temp=0.5):
    all_gates = []
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, PrunableLinear):
                gates = m.get_gates(temp).cpu().numpy().flatten()
                all_gates.extend(gates)
                
    plt.figure(figsize=(10, 6))
    plt.hist(all_gates, bins=100, color='royalblue', alpha=0.7)
    plt.title(f"Gate Distribution (lambda={lmbda}, Temp={temp})")
    plt.xlabel("Gate Value")
    plt.ylabel("Frequency")
    plt.yscale('log') # Use log scale to see small values and spikes clearly
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(f"gate_dist_lambda_{lmbda}.png")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Self-Pruning Neural Network on CIFAR-10")
    parser.add_argument("--lambdas", nargs='+', type=float, default=[1e-5, 1e-4, 5e-4], 
                        help="List of lambda values for Sparsity Loss")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--hidden", type=int, default=512, help="Hidden dimension size")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_loader, test_loader = get_dataloaders()
    
    results_summary = []
    
    for lmbda in args.lambdas:
        # Re-initialize model for each experiment
        model = DeepSelfPruningNet(hidden_dim=args.hidden).to(device)
        
        history = train_spnn(model, train_loader, test_loader, device, lmbda, epochs=args.epochs)
        
        final_acc = history['test_acc'][-1]
        final_sparsity, _, _ = model.get_sparsity_metrics(temp=0.5)
        
        results_summary.append({
            'lambda': lmbda,
            'accuracy': final_acc,
            'sparsity': final_sparsity
        })
        
        # Final visualization for this lambda
        plot_gate_distribution(model, lmbda)
        
        # Save model
        torch.save(model.state_dict(), f"spnn_lambda_{lmbda}.pth")

    print("\n" + "="*40)
    print("FINAL SUMMARY")
    print("="*40)
    print(f"{'Lambda':<10} | {'Test Acc (%)':<15} | {'Sparsity (%)':<15}")
    print("-" * 45)
    for res in results_summary:
        print(f"{res['lambda']:<10} | {res['accuracy']:<15.2f} | {res['sparsity']:<15.2f}")
    
    print("\nVisualizations saved as 'gate_dist_lambda_*.png'")

if __name__ == "__main__":
    main()
