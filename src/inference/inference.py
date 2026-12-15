""""
import torch
from PIL import Image
from torchvision.transforms import functional as F
from model import get_miaaf_model

def test_saved_model(model_path, image_path, device):
    # Load the saved model
    model = get_miaaf_model(num_classes=26)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Load the test image
    img = Image.open(image_path).convert('RGB')
    img_tensor = F.to_tensor(img)
    img_tensor = img_tensor.unsqueeze(0).to(device)

    # Get model predictions
    with torch.no_grad():
        outputs = model(img_tensor)

    # Process the model outputs
    boxes = outputs[0]['boxes'].detach().cpu().numpy()
    labels = outputs[0]['labels'].detach().cpu().numpy()
    scores = outputs[0]['scores'].detach().cpu().numpy()

    # Apply a score threshold (e.g., 0.5)
    keep_indices = scores >= 0.5
    boxes = boxes[keep_indices]
    labels = labels[keep_indices]
    scores = scores[keep_indices]

    # Print the predictions
    for box, label, score in zip(boxes, labels, scores):
        print(f"Class: {label}, Score: {score}, Bounding Box: {box.tolist()}")

    return boxes, labels, scores
"""
import torch
import torchvision
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from training import *


reverse_label_dict = {1: 'Aspect de pleuro-pneumopathie droite',
 2: 'Aspect de pleuro-pneumopathie gauche',
 3: 'Aspect de pneumopathie doite plus marquée et excavée à gauche évocatrice d’une bacillose.',
 4: 'Aspect de pneumopathie droite plus marquée et excavée à droite évocatrice d’une bacillose.',
 5: 'Aspect de pneumopathie gauche plus marquée et excavée à droite évocatrice d’une bacillose.',
 6: 'Aspect de pneumopathie gauche plus marquée et excavée à gauche évocatrice d’une bacillose.',
 7: 'Aspect de pneumopathie para-hilo-basale droite',
 8: 'Epanchement plus important à droite.',
 9: 'Image de pneumopathie basale droite',
 10: 'Image de pneumopathie basale gauche',
 11: 'Image de pneumopathie droite.',
 12: 'Image de pneumopathie gauche',
 13: 'Image de pneumopathie lobaire inférieure doite de type interstitiel',
 14: 'Image de pneumopathie lobaire inférieure droit',
 15: 'Image de pneumopathie lobaire inférieure droite de type interstitiel',
 16: 'Image de pneumopathie lobaire inférieure gauche',
 17: 'Image de pneumopathie lobaire inférieure gauche de type interstitiel',
 18: 'Image de pneumopathie lobaire inférieure gauche de type interstitiel.',
 19: "Lésions fibro-emphysémateuses rétractiles droites",
 20: "Lésions fibro-emphysémateuses rétractiles gauches",
 21: 'bandes d’atélectasie basales droites.',
 22: 'bandes d’atélectasie basales gauche',
 23: 'pleurésie droite de grande abondance',
 24: 'pleurésie gauche de grande abondance',
 25: 'pneumopathie droite de type interstitiel',
 26: 'pneumopathie droite diffuse',
 27: 'pneumopathie gauche de type interstitiel',
 28: 'pneumopathie gauche diffuse',
 29: 'épanchement plus important à gauche'}


@torch.no_grad()
def predict_batch(batch, model, device):
    """
    Gets the predictions for a batch of data.
    Inputs
        batch: tuple
            Tuple containing a batch from the Dataloader.
        model: torch model
        device: str
            Indicates which device (CPU/GPU) to use.
    Returns
        images: list
            List of tensors of the images.
        predictions: list
            List of dicts containing the predictions for the 
            bounding boxes, labels and confidence scores.
    """
    model.to(device)
    model.eval()
    X, _ = unbatch(batch, device = device)
    predictions = model(X)
    return [x.cpu() for x in X], predictions

def predict(model, data_loader, device = "cpu"):
    """
    Gets the predictions for a batch of data.
    Inputs
        model: torch model
        data_loader: torch Dataloader
        device: str
            Indicates which device (CPU/GPU) to use.
    Returns
        images: list
            List of tensors of the images.
        predictions: list
            List of dicts containing the predictions for the 
            bounding boxes, labels and confidence scores.
    """
    images = []
    predictions = []    
    for i, batch in enumerate(data_loader):
        X, p = predict_batch(batch, model, device)
        images = images + X
        predictions = predictions + p
    #print(predictions)    
    return images, predictions

def decode_prediction(prediction, 
                      score_threshold = 0.010, 
                      nms_iou_threshold = 0.2):
    """
    Inputs
        prediction: dict
        score_threshold: float
        nms_iou_threshold: float
    Returns
        prediction: tuple
    """
    
    boxes = prediction["boxes"]
    scores = prediction["scores"]
    labels = prediction["labels"]
    print(boxes)
    print("Scores:", scores)    
    # Remove any low-score predictions.
    if score_threshold is not None:
        want = scores > score_threshold
        print("want", want)
        boxes = boxes[want]
        scores = scores[want]
        labels = labels[want] 
        print("Test 1:", boxes)   
    # Remove any overlapping bounding boxes using NMS.
    if nms_iou_threshold is not None:
        want = torchvision.ops.nms(boxes = boxes, scores = scores, 
                                iou_threshold = nms_iou_threshold)
        boxes = boxes[want]
        scores = scores[want]
        labels = labels[want]    
    
    return (boxes.cpu().numpy(), 
            labels.cpu().numpy(), 
            scores.cpu().numpy())
    


