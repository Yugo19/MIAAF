import os
import json
import torch
from tqdm import tqdm
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision.ops import nms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from model.miaafModel import get_miaaf_model
from data_prepocessing.data_loading import val_dataloader, train_dataloader


model = get_miaaf_model(num_classes=26)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model.to(device)

# Define the loss function
criterion = torch.nn.CrossEntropyLoss()

# Define the optimizer
params = [p for p in model.parameters() if p.requires_grad]
optimizer = optim.SGD(params, lr=0.001, momentum=0.9, weight_decay=0.0005)

# Define the learning rate scheduler
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2, verbose=True)

# Load the validation annotations
val_annotations_file = 'path/to/val/annotations.json'
coco_val = COCO(val_annotations_file)

def evaluate(model, data_loader, device, iou_threshold=0.5):
    model.eval()

    predictions = []
    targets = []

    with torch.no_grad():
        for images, targets_boxes, targets_labels in tqdm(data_loader, desc='Evaluating'):
            images = list(image.to(device) for image in images)
            targets_boxes = [target.to(device) for target in targets_boxes]
            targets_labels = [target.to(device) for target in targets_labels]

            outputs = model(images, targets_boxes)

            for i in range(len(outputs)):
                output = outputs[i]
                boxes = output['boxes'].detach().cpu().numpy()
                labels = output['labels'].detach().cpu().numpy()
                scores = output['scores'].detach().cpu().numpy()

                keep_indices = nms(boxes, scores, iou_threshold)
                boxes = boxes[keep_indices]
                labels = labels[keep_indices]
                scores = scores[keep_indices]

                for box, label, score in zip(boxes, labels, scores):
                    prediction = {'image_id': i, 'category_id': label, 'bbox': box.tolist(), 'score': score}
                    predictions.append(prediction)

                targets.extend(targets_labels[i].detach().cpu().numpy().tolist())

    return predictions, targets

def coco_eval(predictions, targets, coco_gt, iou_threshold=0.5):
    coco_dt = coco_gt.loadRes(predictions)
    coco_eval = COCOeval(coco_gt, coco_dt, iou_threshold)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    metrics = {
        'mAP': coco_eval.stats[0],
        'mAP_50': coco_eval.stats[1],
        'mAP_75': coco_eval.stats[2],
        'mAP_s': coco_eval.stats[3],
        'mAP_m': coco_eval.stats[4],
        'mAP_l': coco_eval.stats[5],
    }

    return metrics

best_mAP = 0.0

for epoch in range(20):
    model.train()

    running_loss = 0.0

    for images, targets_boxes, targets_labels in tqdm(train_dataloader, desc=f'Epoch {epoch + 1}/20'):
        images = list(image.to(device) for image in images)
        targets_boxes = [target.to(device) for target in targets_boxes]
        targets_labels = [target.to(device) for target in targets_labels]

        optimizer.zero_grad()

        outputs = model(images, targets_boxes)

        loss_dict = model.loss(outputs, targets_boxes, targets_labels)
        loss = sum(loss for loss in loss_dict.values())
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_dataloader)
    scheduler.step(train_loss)

    # Evaluate the model on the validation set
    predictions, targets = evaluate(model, val_dataloader, device)
    metrics = coco_eval(predictions, targets, coco_val, iou_threshold=0.5)
    val_mAP = metrics['mAP']

    print(f'Epoch {epoch + 1}/20 - Train Loss: {train_loss:.4f} - Val mAP: {val_mAP:.4f}')

    if val_mAP > best_mAP:
        best_mAP = val_mAP
        torch.save(model.state_dict(), 'best_model.pth')

