import torch
from torch.utils.data import DataLoader, Subset
from utility import MIAAFDataset
from .transform import get_miaaf_transforms

def collate_fn(batch):
    imgs, targets = zip(*batch)

    # Filter out None targets
    imgs = [img for img, tgt in zip(imgs, targets) if tgt is not None]
    targets = [tgt for tgt in targets if tgt is not None]

    # Resize images to a consistent size
    max_height = max(img.shape[1] for img in imgs)
    max_width = max(img.shape[2] for img in imgs)

    imgs_resized = []
    for img in imgs:
        # Add an extra dimension to represent the batch size
        img = img.unsqueeze(0)
        img_resized = torch.nn.functional.interpolate(img, size=(max_height, max_width), mode='bilinear', align_corners=False)
        imgs_resized.append(img_resized.squeeze(0))

    # Stack images and targets
    imgs_stacked = torch.stack(imgs_resized, dim=0)
    print("Images stacked shape:", imgs_stacked.shape)
    return imgs_stacked, targets


# Set the training data transformations
train_transforms = get_miaaf_transforms(train=True)

# Set the inference data transformations
inference_transforms = get_miaaf_transforms(train=False)

# Apply the training data transformations to the training set
train_dataset = MIAAFDataset(img_dir='dataset/images', annotations_file='dataset/result.json', transforms=train_transforms)

# Apply the inference data transformations to the validation and testing sets
val_dataset = MIAAFDataset(img_dir='dataset/images', annotations_file='dataset/result.json', transforms=inference_transforms)
test_dataset = MIAAFDataset(img_dir='dataset/images', annotations_file='dataset/result.json', transforms=inference_transforms)

# Split the dataset into training, validation, and testing sets
indices = torch.randperm(len(train_dataset)).tolist()
train_indices = Subset(train_dataset, indices[:25])
val_indices = Subset(val_dataset, indices[25:32])
test_indices = Subset(test_dataset, indices[32:35])

# Create a DataLoader for training with a batch size of 2 and shuffling enabled
train_dataloader = DataLoader(train_indices, batch_size=2, shuffle=True, num_workers=0, collate_fn=collate_fn)

# Create a DataLoader for validation with a batch size of 1 and shuffling disabled
val_dataloader = DataLoader(val_indices, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)

# Create a DataLoader for testing with a batch size of 1 and shuffling disabled
test_dataloader = DataLoader(test_indices, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
