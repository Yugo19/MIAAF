"""
import torch
from tqdm import tqdm
"""
def evaluate(model, data_loader, device, loss):
    loss = loss
    model.eval()
    predictions = []
    with torch.no_grad():
        for images, targets in data_loader:
            images = list(image.to(device) for image in images)
            #targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            outputs = model(images)
            print(outputs)
            for output, target in zip(outputs, targets):
                boxes = output['boxes']
                labels = output['labels']
                scores = output['scores']
                keep_indices = torch.nonzero(scores >= 0.5).squeeze(1)
                boxes = boxes[keep_indices]
                labels = labels[keep_indices]
                scores = scores[keep_indices]
                for box, label, score in zip(boxes, labels, scores):
                    prediction = {'image_id': target['image_id'].item(), 'category_id': label.item(), 'bbox': box.tolist(), 'score': score.item()}
                    predictions.append(prediction)
                print(predictions)
    return predictions, loss
"""
def train(model, train_dataloader, val_dataloader, optimizer, scheduler, device, coco_val, num_epochs=20):
    best_mAP = 0.0
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, targets in tqdm(train_dataloader, desc=f'Epoch {epoch + 1}/{num_epochs}'):
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad()
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            losses.backward()
            optimizer.step()
            running_loss += losses.item()
        train_loss = running_loss / len(train_dataloader)
        scheduler.step(train_loss)
        with torch.no_grad():
            predictions = evaluate(model, val_dataloader, device)
            metrics = coco_eval(predictions, coco_val)
            if metrics is not None:
                val_mAP = metrics['mAP']
                print(f'Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.4f} - Val mAP: {val_mAP:.4f}')
                if val_mAP > best_mAP:
                    best_mAP = val_mAP
                    torch.save(model.state_dict(), 'best_model.pth')
            else:
                print(f'Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.4f} - No predictions generated for validation')
"""

import torch
from torch_snippets import Report
import torchvision
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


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


def unbatch(batch, device):
    """
    Unbatches a batch of data from the Dataloader.
    Inputs
        batch: tuple
            Tuple containing a batch from the Dataloader.
        device: str
            Indicates which device (CPU/GPU) to use.
    Returns
        X: list
            List of images.
        y: list
            List of dictionaries.
    """
    X, y = batch
    X = [x.to(device) for x in X]
    y = [{k: v.to(device) for k, v in t.items()} for t in y]
    return X, y
def train_batch(batch, model, optimizer, device, clip_value):
    """
    Uses back propagation to train a model.
    Inputs
        batch: tuple
            Tuple containing a batch from the Dataloader.
        model: torch model
        optimizer: torch optimizer
        device: str
            Indicates which device (CPU/GPU) to use.
    Returns
        loss: float
            Sum of the batch losses.
        losses: dict
            Dictionary containing the individual losses.
    """
    model.train()
    X, y = unbatch(batch, device = device)    
    optimizer.zero_grad()
    losses = model(X, y)
    loss = sum(loss for loss in losses.values())    
    loss.backward()
    #torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=clip_value)
    optimizer.step()    
    return loss, losses


@torch.no_grad()
def validate_batch(batch, model, optimizer, device):
    """
    Evaluates a model's loss value using validation data.
    Inputs
        batch: tuple
            Tuple containing a batch from the Dataloader.
        model: torch model
        optimizer: torch optimizer
        device: str
            Indicates which device (CPU/GPU) to use.
    Returns
        loss: float
            Sum of the batch losses.
        losses: dict
            Dictionary containing the individual losses.
    """
    model.train()
    X, y = unbatch(batch, device = device)    
    optimizer.zero_grad()
    losses = model(X, y)
    loss = sum(loss for loss in losses.values())    
    return loss, losses


def train_fasterrcnn(model,
                     optimizer,
                     scheduler,
                     n_epochs,
                     train_loader,
                     vald_loader,
                     test_loader,
                     log=None,
                     keys=None,
                     device="cpu"):
    """
    Trains a FasterRCNN model using train and validation
    Dataloaders over n_epochs.
    Returns a Report on the training and validation losses.

    Inputs
        model: FasterRCNN
        optimizer: torch optimizer
        scheduler: torch scheduler
        n_epochs: int
            Number of epochs to train.
        train_loader: DataLoader
        test_loader: DataLoader
        log: Record
            torch_snippet Record to record training progress.
        keys: list
            List of strs containing the FasterRCNN loss names.
        device: str
            Indicates which device (CPU/GPU) to use.
    Returns
        log: Record
            torch_snippet Record containing the training records.
    """
    if log is None:
        log = Report(n_epochs)
    if keys is None:
        # FasterRCNN loss names.
        keys = ["loss_classifier",
                "loss_box_reg",
                "loss_objectness",
                "loss_rpn_box_reg"]
    model.to(device)
    clip_value = 1.0
    for epoch in range(n_epochs):
        N = len(train_loader)
        for ix, batch in enumerate(train_loader):
            loss, losses = train_batch(batch, model,
                                      optimizer, device, clip_value)
            # Record the current train loss.
            pos = epoch + (ix + 1) / N
            log.record(pos=pos, trn_loss=loss.item(),
                       end="\r")
        if vald_loader is not None:
            N = len(vald_loader)
            for ix, batch in enumerate(vald_loader):
                loss, losses = validate_batch(batch, model,
                                              optimizer, device)
                #evaluate(model, vald_loader, device)
                # Record the current validation loss.
                pos = epoch + (ix + 1) / N
                log.record(pos=pos, val_loss=loss.item(),
                           end="\r")
        log.report_avgs(epoch + 1)
        # Update the learning rate at the end of each epoch
        scheduler.step()
    images, predictions = predict(model, test_loader, device)
    
    torch.save(model.state_dict(), "miaaf4.pth")
    return log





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
    print(predictions)    
    return images, predictions

def decode_prediction(prediction, 
                      score_threshold = 0.5, 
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
    # Remove any low-score predictions.
    if score_threshold is not None:
        want = scores > score_threshold
        boxes = boxes[want]
        scores = scores[want]
        labels = labels[want]    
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
    


if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")




