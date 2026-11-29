import torch.nn as nn
from torchvision.models import mobilenet_v2

def build_model(num_classes=10, width_mult=1.0, dropout=0.2):
    model = mobilenet_v2(weights=None, width_mult=width_mult)
    model.classifier[0] = nn.Dropout(p=dropout)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model
