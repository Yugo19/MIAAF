import torch
import pandas as pd
import os
import json
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision.transforms import functional as F

class MIAAFDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, annotations_file, transforms=None, indices=None):
        self.img_dir = img_dir
        self.transforms = transforms

        with open(annotations_file, 'r') as f:
            self.coco_data = json.load(f)

        self.images = self.coco_data['images']
        self.annotations = self.coco_data['annotations']
        self.indices=indices

    def __len__(self):
            return len(self.images)

    def __getitem__(self, idx):
        idx = self.indices[idx]
        img_info = self.images[idx]
        img_path = os.path.join(self.img_dir, img_info['file_name'].split('/')[2])
        img = Image.open(img_path).convert('RGB')

        annotations = [ann for ann in self.annotations if ann['image_id'] == img_info['id']]

        boxes = []
        labels = []
        for ann in annotations:
            x, y, w, h = ann['bbox']
            boxes.append([x, y, x + w, y + h])
            labels.append(ann['category_id'])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        if self.transforms is not None:
            img, boxes = self.transforms(img, boxes)

        return img, boxes, labels