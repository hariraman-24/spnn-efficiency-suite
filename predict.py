import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from spnn_cifar10 import InferenceModel, StandardResBlock # Standard classes we moved to top-level
import argparse
import time
import os

def load_collapsed_model(model_path):
    # Determine hidden_dim based on file size or try both
    # 256 hidden_dim models are ~1MB, 512 hidden_dim models are ~4MB (standard linear)
    # Actually, our .pth files are ~8MB because they contain the gate scores too.
    # But recovered models are standard PyTorch dicts.
    
    # For simplicity, we just use the architecture from the training script
    # and load state dict. Since we are in the same repo, we can re-initialize.
    from spnn_cifar10 import DeepSelfPruningNet
    
    # We need to know if it's a recovered model (standard) or a prunable model (gated)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Let's check the state dict keys
    state_dict = torch.load(model_path, map_location='cpu')
    is_standard = 'features.0.weight' in state_dict or 'features.weight' in state_dict
    
    if not is_standard:
        # It's a prunable model, collapse it first
        try:
            base = DeepSelfPruningNet(hidden_dim=256)
            base.load_state_dict(state_dict)
        except:
            base = DeepSelfPruningNet(hidden_dim=512)
            base.load_state_dict(state_dict)
        model = base.collapse_to_standard_model()
    else:
        # It's a recovered/collapsed model already
        # We need to rebuild the InferenceModel structure
        # Designing a generic Loader for our specific architecture:
        # [FC, ReLU, BN, ResBlock, ResBlock, FC]
        # In a real production app, we would use TorchScript or ONNX to avoid this.
        # For this demo, we'll just use the collapse_to_standard_model on a dummy base.
        try:
            base = DeepSelfPruningNet(hidden_dim=256)
        except:
            base = DeepSelfPruningNet(hidden_dim=512)
        model = base.collapse_to_standard_model()
        model.load_state_dict(state_dict)
        
    return model.to(device)

def run_inference(image_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    
    # 1. Load Model
    print(f"[*] Loading Model: {os.path.basename(model_path)}")
    model = load_collapsed_model(model_path)
    model.eval()
    
    # 2. Preprocess Image
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    
    img = Image.open(image_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0).to(device)
    
    # 3. Predict & Profile
    print(f"[*] Running Inference on {os.path.basename(image_path)}...")
    start_time = time.perf_counter()
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1).squeeze()
    latency = (time.perf_counter() - start_time) * 1000
    
    # 4. Results
    top_prob, top_catid = torch.topk(probabilities, 1)
    
    print("\n" + "="*30)
    print("      INFERENCE RESULT")
    print("="*30)
    print(f"PREDICTION:  {classes[top_catid[0]].upper()}")
    print(f"CONFIDENCE:  {top_prob[0].item()*100:.2f}%")
    print(f"LATENCY:     {latency:.4f} ms")
    print("="*30)
    print("Status: ELITE EFFICIENCY (COLLAPSED MODEL)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SPNN Inference CLI")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--model", type=str, default="spnn_lambda_10.0_recovered.pth", help="Path to model .pth")
    args = parser.parse_args()
    
    if os.path.exists(args.image) and os.path.exists(args.model):
        run_inference(args.image, args.model)
    else:
        print("Error: Image or Model file not found.")
