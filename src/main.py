from training import *
from model import get_miaaf_model
from torch.optim import lr_scheduler
from pycocotools.coco import COCO
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from data_prepocessing import val_dataloader, train_dataloader

model = get_miaaf_model(num_classes=30)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model.to(device)

# Define the loss function
criterion = torch.nn.CrossEntropyLoss()

# Define the optimizer
params = [p for p in model.parameters() if p.requires_grad]
optimizer = optim.SGD(params, lr=0.001, momentum=0.9, weight_decay=0.0005)

# Define the learning rate scheduler
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)

# Load the validation annotations
val_annotations_file = 'dataset/result.json'
coco_val = COCO(val_annotations_file)

# Set the number of epochs
num_epochs = 20

# Train the model
train(model, train_dataloader, val_dataloader, optimizer, scheduler, device, coco_val, num_epochs=num_epochs)
