import torch
from torch.utils.data import DataLoader, Subset
from .transform import get_coco_transforms
from src.utils.miaafDataSet import MIAAFDataset


def collate_fn(batch):
    imgs, boxes, labels = zip(*batch)

    # Pad the bounding boxes and labels to create a tensor with a fixed shape
    max_boxes = max(len(box) for box in boxes)
    padded_boxes = torch.zeros((len(boxes), max_boxes, 4), dtype=torch.float32)
    padded_labels = torch.zeros((len(boxes), max_boxes), dtype=torch.int64)

    for i, (box, label) in enumerate(zip(boxes, labels)):
        padded_boxes[i, :len(box)] = box
        padded_labels[i, :len(label)] = label

    # Stack the images into a single tensor
    imgs = torch.stack(imgs, dim=0)

    return imgs, padded_boxes, padded_labels


# Initialize the MIAAF dataset
dataset = MIAAFDataset(img_dir='path/to/images', annotations_file='path/to/annotations.json', transforms=None)

# Split the dataset into training, validation, and testing sets
indices = torch.randperm(len(dataset)).tolist()
train_indices = indices[:int(len(dataset) * 0.7)]
val_indices = indices[int(len(dataset) * 0.7):int(len(dataset) * 0.9)]
test_indices = indices[int(len(dataset) * 0.9):]

# Set the training data transformations
train_transforms = get_coco_transforms(train=True)

# Set the inference data transformations
inference_transforms = get_coco_transforms(train=False)

# Apply the training data transformations to the training set
train_dataset = MIAAFDataset(img_dir='dataset\\images', annotations_file='dataset\\result.json', transforms=train_transforms, indices=train_indices)

# Apply the inference data transformations to the validation and testing sets
val_dataset = MIAAFDataset(img_dir='dataset\\images', annotations_file='dataset\\result.json', transforms=inference_transforms, indices=val_indices)
test_dataset = MIAAFDataset(img_dir='dataset\\images', annotations_file='dataset\\result.json', transforms=inference_transforms, indices=test_indices)

# Create a DataLoader for training with a batch size of 2 and shuffling enabled
train_dataloader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=4, collate_fn=collate_fn)

# Create a DataLoader for validation with a batch size of 1 and shuffling disabled
val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=4, collate_fn=collate_fn)

# Create a DataLoader for testing with a batch size of 1 and shuffling disabled
test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4, collate_fn=collate_fn)
