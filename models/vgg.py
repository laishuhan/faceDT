"""VGG16 image branch with an optional task-specific classifier."""

from torch import nn
from torchvision.models import VGG16_Weights, vgg16 as build_vgg16


def vgg16(pretrained=True, progress=True, num_classes=1000):
    if not pretrained:
        return build_vgg16(weights=None, num_classes=num_classes)
    model = build_vgg16(weights=VGG16_Weights.IMAGENET1K_V1, progress=progress)
    if num_classes != 1000:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model
