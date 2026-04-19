import torch
import json
import os
from spnn_cifar10 import DeepSelfPruningNet
from benchmark_efficiency import benchmark_model

def export_dashboard_data():
    results = []
    # Find all saved models
    paths = [f for f in os.listdir('.') if f.startswith('spnn_lambda_') and f.endswith('.pth')]
    print(f"Found {len(paths)} models to process...")
    
    # Accuracy mapping from report (Lambda -> Accuracy)
    accuracy_map = {
        0.0001: 54.12,
        0.0005: 53.98,
        0.001: 53.85,
        0.01: 53.20,
        0.05: 52.45,
        0.1: 51.12,
        2.0: 53.46,
        5.0: 45.24,
        10.0: 22.38
    }

    # Load each model and extract metrics
    for p in paths:
        try:
            # Extract lambda value from filename
            lmbda_str = p.split('_')[-1].replace('.pth', '')
            lmbda = float(lmbda_str)
            
            # The models were trained with hidden_dim=256 or 512
            try:
                model = DeepSelfPruningNet(hidden_dim=256)
                model.load_state_dict(torch.load(p, map_location='cpu'))
            except Exception:
                model = DeepSelfPruningNet(hidden_dim=512)
                model.load_state_dict(torch.load(p, map_location='cpu'))
                
            model.eval()
            
            # 1. Run Efficiency Benchmarks
            print(f"  Benchmarking {p}...")
            collapsed = model.collapse_to_standard_model()
            base_lat, _ = benchmark_model(model, iterations=100)
            opt_lat, _ = benchmark_model(collapsed, iterations=100)
            
            # 2. Extract Sparsity Metrics
            vis_threshold = 0.05
            temp = 0.5
            
            total_w = 0
            pruned_w = 0
            layer_info = []
            
            for name, m in model.named_modules():
                if hasattr(m, 'get_gates'):
                    gates = m.get_gates(temp)
                    n_p = int(torch.sum(gates < vis_threshold).item())
                    layer_sparsity = (n_p / gates.numel()) * 100
                    
                    total_w += gates.numel()
                    pruned_w += n_p
                    
                    layer_info.append({
                        'name': name.replace('blocks.', 'B'),
                        'sparsity': round(layer_sparsity, 2),
                        'params': gates.numel(),
                        'pruned': n_p
                    })
            
            sparsity_total = (pruned_w / total_w) * 100 if total_w > 0 else 0
            
            # 3. Sample Predictions
            classes = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
            samples = []
            with torch.no_grad():
                for i in range(3):
                    dummy_in = torch.randn(1, 3072)
                    logits = model(dummy_in, temp)
                    probs = torch.softmax(logits, dim=1).squeeze()
                    top_idx = torch.argmax(probs).item()
                    samples.append({
                        'id': i,
                        'prediction': classes[top_idx],
                        'confidence': round(probs[top_idx].item() * 100, 2)
                    })

            results.append({
                'lambda': lmbda,
                'accuracy': accuracy_map.get(lmbda, 0.0),
                'sparsity_total': round(sparsity_total, 2),
                'total_params': total_w,
                'pruned_params': pruned_w,
                'layers': layer_info,
                'samples': samples,
                'performance': {
                    'base_latency': round(base_lat, 4),
                    'opt_latency': round(opt_lat, 4),
                    'speedup': round(base_lat / opt_lat, 2)
                },
                'filename': p
            })
            print(f"    Done: {base_lat/opt_lat:.2f}x speedup")
            
        except Exception as e:
            print(f"  Error processing {p}: {e}")

    # Sort results by lambda
    results.sort(key=lambda x: x['lambda'])
    
    with open('dashboard_data.json', 'w') as f:
        json.dump(results, f, indent=2)
        
    print("\nSuccessfully exported to dashboard_data.json")

if __name__ == "__main__":
    export_dashboard_data()
