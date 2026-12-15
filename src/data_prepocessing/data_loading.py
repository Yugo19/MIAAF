"""
import torch
from torch.utils.data import DataLoader, Subset
from utility import MIAAFDataset
from .transform import get_miaaf_transforms

def collate_fn(batch):
    return tuple(zip(*batch))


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
"""

import torch
from sklearn.model_selection import train_test_split
from utility import MIAAFDataset
from .transform import get_transform

# Train dataset. 
# Set train = True to apply the training image transforms.
train_ds = MIAAFDataset("dataset", get_transform(train = True))
# Validation dataset.
val_ds = MIAAFDataset("dataset", get_transform(train = False))
# Test dataset.
test_ds = MIAAFDataset("dataset", get_transform(train = False))

# Randomly shuffle all the data.
indices = torch.randperm(len(train_ds)).tolist()
# We split the entire data into 80/20 train-test splits. We further
# split the train set into 80/20 train-validation splits. 
# # Train dataset: 64% of the entire data, or 80% of 80%.
train_ds = torch.utils.data.Subset(train_ds,
           indices[:int(len(indices) * 0.64)])
# Validation dataset: 16% of the entire data, or 20% of 80%.
val_ds = torch.utils.data.Subset(val_ds, 
         indices[int(len(indices) * 0.64):int(len(indices) * 0.8)])
# Test dataset: 20% of the entire data.
test_ds = torch.utils.data.Subset(test_ds, 
          indices[int(len(indices) * 0.8):])

# Collate image-target pairs into a tuple.
def collate_fn(batch):
    return tuple(zip(*batch))

# Create the DataLoaders from the Datasets.
train_dl = torch.utils.data.DataLoader(train_ds, 
                                 batch_size = 4, 
                                 shuffle = True, 
                        collate_fn = collate_fn)

val_dl = torch.utils.data.DataLoader(val_ds, 
                             batch_size = 4, 
                            shuffle = False, 
                    collate_fn = collate_fn)

test_dl = torch.utils.data.DataLoader(test_ds, 
                               batch_size = 4, 
                              shuffle = False, 
                      collate_fn = collate_fn)
