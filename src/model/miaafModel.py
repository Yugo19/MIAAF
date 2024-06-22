import torch
import torch.nn as nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def get_miaaf_model(num_classes, backbone='resnet50', pretrained=True, pretrained_backbone=True):
    """
    Returns a modified Faster R-CNN model with the specified number of classes and backbone architecture.

    Args:
        num_classes (int): Number of object classes (including the background class).
        backbone (str, optional): Backbone architecture. Default is 'resnet50'.
        pretrained (bool, optional): Whether to use a pre-trained model. Default is True.
        pretrained_backbone (bool, optional): Whether to use a pre-trained backbone. Default is True.

    Returns:
        model (nn.Module): Modified Faster R-CNN model.
    """
    # Load a pre-trained Faster R-CNN model with the specified backbone
    model = FasterRCNN(backbone=backbone, num_classes=num_classes, pretrained=pretrained, pretrained_backbone=pretrained_backbone)

    # Define a new anchor generator
    anchor_generator = AnchorGenerator(sizes=((32, 64, 128, 256, 512),), aspect_ratios=((0.5, 1.0, 2.0),))

    # Get the RPN head
    rpn_head = model.rpn.head

    # Modify the number of output channels in the RPN head
    new_rpn_head = nn.Conv2d(rpn_head.out_channels, num_classes * 4, kernel_size=1, stride=1, padding=0)

    # Replace the original RPN head with the new one
    model.rpn.head = new_rpn_head

    # Update the anchor generator in the RPN
    model.rpn.anchor_generator = anchor_generator

    # Replace the classifier head with a new one that has the specified number of output classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model