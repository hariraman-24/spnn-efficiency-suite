import torch
import torch.nn as nn
import torch.optim as optim
from spnn_cifar10 import DeepSelfPruningNet, get_dataloaders, evaluate_acc
import os
import argparse

def fine_tune_collapsed(model_path, epochs=5, lr=5e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model for fine-tuning: {model_path}")
    
    # 1. Load the original prunable model
    try:
        base_model = DeepSelfPruningNet(hidden_dim=256)
        base_model.load_state_dict(torch.load(model_path, map_location='cpu'))
    except:
        base_model = DeepSelfPruningNet(hidden_dim=512)
        base_model.load_state_dict(torch.load(model_path, map_location='cpu'))
        
    # 2. Collapse it to the optimized fixed architecture
    # No more pruning logic, just pure weights.
    model = base_model.collapse_to_standard_model()
    model = model.to(device)
    
    # 3. Setup standard training data
    train_loader, test_loader = get_dataloaders(batch_size=128)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    initial_acc = evaluate_acc(model, test_loader, device)
    print(f"Initial Accuracy: {initial_acc:.2f}%")
    
    # 4. Fine-tuning loop (Accuracy Recovery)
    print(f"Starting Fine-tuning for {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        test_acc = evaluate_acc(model, test_loader, device)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | Test Acc: {test_acc:.2f}%")
        
    # 5. Save the recovered model
    output_path = model_path.replace('.pth', '_recovered.pth')
    torch.save(model.state_dict(), output_path)
    print(f"DONE Accuracy Recovery Complete. Saved to: {output_path}")
    return test_acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    
    if os.path.exists(args.model):
        fine_tune_collapsed(args.model, epochs=args.epochs)
    else:
        print("Model file not found.")
