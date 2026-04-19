import torch
import time
import numpy as np
from spnn_cifar10 import DeepSelfPruningNet

def benchmark_model(model, input_shape=(1, 3072), iterations=500):
    """Benchmarks inference latency for a given model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    
    dummy_input = torch.randn(*input_shape).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(50):
            _ = model(dummy_input)
            
    # Measure
    latencies = []
    with torch.no_grad():
        for _ in range(iterations):
            start = time.perf_counter()
            _ = model(dummy_input)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - start)
            
    avg_latency = np.mean(latencies) * 1000 # to ms
    std_latency = np.std(latencies) * 1000
    
    return avg_latency, std_latency

def run_efficiency_suite(model_path):
    print(f"Benchmarking Efficiency for {model_path}...")
    
    # 1. Base Model (Gated Architecture)
    try:
        base_model = DeepSelfPruningNet(hidden_dim=256)
        base_model.load_state_dict(torch.load(model_path, map_location='cpu'))
    except Exception:
        base_model = DeepSelfPruningNet(hidden_dim=512)
        base_model.load_state_dict(torch.load(model_path, map_location='cpu'))
        
    # 2. Collapsed Model (Optimized Architecture)
    collapsed_model = base_model.collapse_to_standard_model()
    
    # Benchmark single sample (Real-time Latency)
    base_lat, _ = benchmark_model(base_model, input_shape=(1, 3072))
    opt_lat, _ = benchmark_model(collapsed_model, input_shape=(1, 3072))
    
    speedup = base_lat / opt_lat
    savings = (1 - (opt_lat / base_lat)) * 100
    
    print(f"  Base Latency: {base_lat:.4f} ms")
    print(f"  Opt. Latency:  {opt_lat:.4f} ms")
    print(f"  Speedup:      {speedup:.2f}x faster")
    print(f"  Time Saved:   {savings:.2f}%")
    
    return {
        'base_latency_ms': round(base_lat, 4),
        'opt_latency_ms': round(opt_lat, 4),
        'speedup': round(speedup, 2),
        'time_saved_pct': round(savings, 2)
    }

if __name__ == "__main__":
    # Test on one model
    import os
    models = [f for f in os.listdir('.') if f.startswith('spnn_lambda_') and f.endswith('.pth')]
    if models:
        run_efficiency_suite(models[-1])
