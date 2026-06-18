import argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from dataset import get_dataloaders
from torchvision import transforms

from models.bcnn import BayesianCNN
from models.baselines import get_resnet18, get_vgg16, get_mobilenet_v2

def predict_bayesian(model, image_tensor, device, num_samples=50, uncertainty_threshold=0.2):
    model.eval()
    # In torchbnn (and Bayesian models generally), evaluating multiple times 
    # gives varying results due to sampling from weight distributions.
    outputs = []
    
    with torch.no_grad():
        for _ in range(num_samples):
            # The weights are sampled each forward pass in bnn layers
            out = model(image_tensor)
            probs = F.softmax(out, dim=1)
            outputs.append(probs.cpu().numpy())
            
    outputs = np.array(outputs) # Shape: (num_samples, batch_size, num_classes)
    
    # Calculate Mean and Variance across the samples
    mean_probs = np.mean(outputs, axis=0)
    std_probs = np.std(outputs, axis=0)
    
    # Let's take the standard deviation of the predicted class as our uncertainty metric
    predicted_class = np.argmax(mean_probs, axis=1)
    
    results = []
    classes = ["O", "X"]
    
    for i in range(len(predicted_class)):
        cls_idx = predicted_class[i]
        uncertainty = std_probs[i, cls_idx]
        
        if uncertainty > uncertainty_threshold:
            print(f"Sample {i}: Predicted {classes[cls_idx]} but UNCERTAINTY is too high ({uncertainty:.4f}). Classifying as UNKNOWN.")
            results.append("Unknown")
        else:
            print(f"Sample {i}: Confident Prediction: {classes[cls_idx]} (Uncertainty: {uncertainty:.4f})")
            results.append(classes[cls_idx])
            
    return results

def predict_standard(model, image_tensor, device):
    model.eval()
    with torch.no_grad():
        out = model(image_tensor)
        probs = F.softmax(out, dim=1)
    
    predicted_class = torch.argmax(probs, dim=1).cpu().numpy()
    classes = ["O", "X"]
    
    results = [classes[idx] for idx in predicted_class]
    for i, res in enumerate(results):
        print(f"Sample {i}: Standard Model Prediction: {res} (Confidence: {probs[i, predicted_class[i]]:.4f})")
        
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Squat Posture (O/X/Unknown)")
    parser.add_argument('--image_path', type=str, required=True, help="Path to input image")
    parser.add_argument('--model', type=str, default='bcnn', choices=['bcnn', 'resnet18', 'vgg16', 'mobilenet_v2'])
    parser.add_argument('--weights', type=str, required=True, help="Path to weights file")
    parser.add_argument('--threshold', type=float, default=0.15, help="Uncertainty threshold for Unknown classification")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if args.model == 'bcnn':
        model = BayesianCNN(num_classes=2).to(device)
    elif args.model == 'resnet18':
        model = get_resnet18(num_classes=2).to(device)
    elif args.model == 'vgg16':
        model = get_vgg16(num_classes=2).to(device)
    elif args.model == 'mobilenet_v2':
        model = get_mobilenet_v2(num_classes=2).to(device)
        
    model.load_state_dict(torch.load(args.weights, map_location=device))
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    try:
        img = Image.open(args.image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)
    except Exception as e:
        print(f"Error loading image: {e}")
        exit()
        
    if args.model == 'bcnn':
        predict_bayesian(model, img_tensor, device, num_samples=100, uncertainty_threshold=args.threshold)
    else:
        # Standard models don't have natural uncertainty, so they always return O/X
        # A pseudo-unknown could be added by checking softmax score, but it's not well-calibrated compared to Bayesian NN
        predict_standard(model, img_tensor, device)
