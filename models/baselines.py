import torch.nn as nn
from torchvision.models import resnet18, vgg16, mobilenet_v2
from torchvision.models.resnet import ResNet18_Weights
from torchvision.models.vgg import VGG16_Weights
from torchvision.models.mobilenetv2 import MobileNet_V2_Weights

def get_resnet18(num_classes=2):
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

def get_vgg16(num_classes=2):
    model = vgg16(weights=VGG16_Weights.DEFAULT)
    num_ftrs = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(num_ftrs, num_classes)
    return model

def get_mobilenet_v2(num_classes=2):
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    return model
