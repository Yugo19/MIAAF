import os
import json
import torch
from tqdm import tqdm
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision.ops import nms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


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

def train(model, train_dataloader, val_dataloader, optimizer, scheduler, device, coco_val, num_epochs=20):
    best_mAP = 0.0

    for epoch in range(num_epochs):
        model.train()

        running_loss = 0.0

        for images, targets_boxes, targets_labels in tqdm(train_dataloader, desc=f'Epoch {epoch + 1}/{num_epochs}'):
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
        with torch.no_grad():
            predictions, targets = evaluate(model, val_dataloader, device)
            metrics = coco_eval(predictions, targets, coco_val, iou_threshold=0.5)
            val_mAP = metrics['mAP']

        print(f'Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.4f} - Val mAP: {val_mAP:.4f}')

        if val_mAP > best_mAP:
            best_mAP = val_mAP
            torch.save(model.state_dict(), 'best_model.pth')