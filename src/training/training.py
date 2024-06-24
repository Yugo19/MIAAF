import torch
from tqdm import tqdm
from torchvision.ops import nms
from pycocotools.cocoeval import COCOeval

def evaluate(model, data_loader, device, iou_threshold=0.5):
    model.eval()

    predictions = []

    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(tqdm(data_loader, desc='Evaluating')):
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Debugging: Print input images and targets
            print(f"Batch {batch_idx} Images:", images)
            print(f"Batch {batch_idx} Targets:", targets)

            # Get model outputs
            outputs = model(images)

            # Debugging: Print model outputs
            print(f"Batch {batch_idx} Model Outputs:", outputs)

            for i, output in enumerate(outputs):
                if output['boxes'].numel() == 0:
                    print(f"No boxes detected for image {i} in batch {batch_idx}")
                    continue

                boxes = output['boxes'].detach().cpu().numpy()
                labels = output['labels'].detach().cpu().numpy()
                scores = output['scores'].detach().cpu().numpy()

                keep_indices = nms(torch.tensor(boxes), torch.tensor(scores), iou_threshold)
                boxes = boxes[keep_indices]
                labels = labels[keep_indices]
                scores = scores[keep_indices]

                for box, label, score in zip(boxes, labels, scores):
                    prediction = {'image_id': targets[i]['image_id'].item(), 'category_id': label, 'bbox': box.tolist(), 'score': score}
                    predictions.append(prediction)

    if len(predictions) == 0:
        print("No predictions generated.")

    return predictions

def coco_eval(predictions, coco_gt, iou_threshold=0.5):
    print(f"Number of predictions: {len(predictions)}")
    if len(predictions) == 0:
        print("Predictions list is empty.")
        return

    coco_dt = coco_gt.loadRes(predictions)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.params.iouThrs = [iou_threshold]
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
    
    # Initialize val_mAP to a default value
    val_mAP = 0
    
    for epoch in range(num_epochs):
        model.train()

        running_loss = 0.0

        for images, targets in tqdm(train_dataloader, desc=f'Epoch {epoch + 1}/{num_epochs}'):
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            print(f"Images:", images)
            print(f"Targets:", targets)

            optimizer.zero_grad()

            # Forward pass
            loss_dict = model(images, targets)

            # Compute total loss
            losses = sum(loss for loss in loss_dict.values())
            losses.backward()

            optimizer.step()

            running_loss += losses.item()

        train_loss = running_loss / len(train_dataloader)
        scheduler.step(train_loss)

        # Evaluate the model on the validation set
        with torch.no_grad():
            predictions = evaluate(model, val_dataloader, device)
            metrics = coco_eval(predictions, coco_val)

            if metrics is not None:
                val_mAP = metrics['mAP']
                print(f'Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.4f} - Val mAP: {val_mAP:.4f}')

                # Save the best model based on validation mAP
                if val_mAP > best_mAP:
                    best_mAP = val_mAP
                    torch.save(model.state_dict(), 'best_model.pth')
            else:
                print(f'Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.4f} - No predictions generated for validation')