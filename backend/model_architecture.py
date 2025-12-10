import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.xception import xception
import torch.nn as nn

def DeepfakeModel(num_classes=2):
    return xception(num_classes=num_classes)
