"""
import torch
import torch.nn as nn
from torchvision import models as M
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.resnet import resnet50
from torchvision.ops import MultiScaleRoIAlign

"""
"""
def get_miaaf_model(num_classes, ):
"""
"""
    Returns a modified Faster R-CNN model with the specified number of classes and backbone architecture.

    Args:
        num_classes (int): Number of object classes (including the background class).
        backbone_name (str, optional): Backbone architecture. Default is 'resnet50'.
        pretrained (bool, optional): Whether to use a pre-trained model. Default is True.
        pretrained_backbone (bool, optional): Whether to use a pre-trained backbone. Default is True.

    Returns:
        model (nn.Module): Modified Faster R-CNN model.
"""
"""
    # Load a pre-trained resnet50 model and modify it to use it as a backbone
    backbone = M.resnet50(weights=M.ResNet50_Weights.DEFAULT)
    # Remove the fully connected layer
    backbone = nn.Sequential(*list(backbone.children())[:-2])
    # Add the required out_channels attribute
    backbone.out_channels = 2048

    # Create the anchor generator
    anchor_generator = AnchorGenerator(
        sizes=((32, 64, 128, 256, 512),),
        aspect_ratios=((0.5, 1.0, 2.0),)
    )

    # Create the RoI align layer
    roi_pooler = MultiScaleRoIAlign(
        featmap_names=['0'],
        output_size=7,
        sampling_ratio=2
    )

    # Create the Faster R-CNN model
    model = FasterRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler
    )

    # Get the number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    # Replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model
"""

from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def get_miaaf_model(num_classes = 29, 
                               feature_extraction = True):
    """
    Inputs
        num_classes: int
            Number of classes to predict. Must include the 
            background which is class 0 by definition!
        feature_extraction: bool
            Flag indicating whether to freeze the pre-trained 
            weights. If set to True the pre-trained weights will be  
            frozen and not be updated during.
    Returns
        model: FasterRCNN
    """
    # Load the pretrained faster r-cnn model.
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)   
    # If True, the pre-trained weights will be frozen.
    if feature_extraction == True:
        for p in model.parameters():
            p.requires_grad = False    
    # Replace the original 91 class top layer with a new layer
    # tailored for num_classes.
    in_feats = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feats,
                                                   num_classes)    
    
    return model