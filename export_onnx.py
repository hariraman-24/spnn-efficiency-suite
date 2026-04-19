import torch
import os
from spnn_cifar10 import DeepSelfPruningNet

def export_to_onnx(model_path, output_name=None):
    if output_name is None:
        output_name = model_path.replace('.pth', '.onnx')
    
    print(f"Exporting {model_path} to ONNX format...")
    
    # 1. Load the base model
    try:
        model = DeepSelfPruningNet(hidden_dim=256)
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
    except Exception:
        model = DeepSelfPruningNet(hidden_dim=512)
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        
    model.eval()
    
    # 2. Collapse to optimized standard model
    collapsed = model.collapse_to_standard_model()
    collapsed.eval()
    
    # 3. Create dummy input
    dummy_input = torch.randn(1, 3072)
    
    # 4. Export
    torch.onnx.export(
        collapsed,
        dummy_input,
        output_name,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    
    print(f"✅ Exported to {output_name}")
    
    # 5. Simple internal verification
    with torch.no_grad():
        torch_out = collapsed(dummy_input)
    
    # Check if file exists
    if os.path.exists(output_name):
        size_kb = os.path.getsize(output_name) / 1024
        print(f"📊 ONNX File Size: {size_kb:.2f} KB")
        return True
    return False

if __name__ == "__main__":
    # Export all models
    models = [f for f in os.listdir('.') if f.startswith('spnn_lambda_') and f.endswith('.pth')]
    for m in models:
        export_to_onnx(m)
