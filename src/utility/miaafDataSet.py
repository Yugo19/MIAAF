"""
import os
import json
import torch
from PIL import Image
from torch.utils.data import Dataset

class MIAAFDataset(Dataset):
    def __init__(self, img_dir, annotations_file, transforms=None):
        self.img_dir = img_dir
        self.transforms = transforms

        with open(annotations_file, 'r') as f:
            self.coco_data = json.load(f)

        self.images = self.coco_data['images']
        self.annotations = self.coco_data['annotations']

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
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

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        # Check if there are valid boxes before applying transformations
        if boxes.shape[0] > 0 and self.transforms is not None:
            img, boxes = self.transforms(img, boxes)

        target = {'boxes': boxes, 'labels': labels}
        return img, target
"""



import PIL
import torch
import os
import time
import xml.etree.ElementTree as ET

# Connect to the GPU if one exists.

    
def xml_to_dict(xml_path):
    # Decode the .xml file
    tree = ET.parse(xml_path)
    root = tree.getroot()    
    # Return the image size, object label and bounding box 
    # coordinates together with the filename as a dict.
    return {"filename": xml_path,
            "image_width": int(root.find("./size/width").text),
            "image_height": int(root.find("./size/height").text),
            "image_channels": int(root.find("./size/depth").text),
            "label": root.find("./object/name").text,
            "x1": int(root.find("./object/bndbox/xmin").text),
            "y1": int(root.find("./object/bndbox/ymin").text),
            "x2": int(root.find("./object/bndbox/xmax").text),
            "y2": int(root.find("./object/bndbox/ymax").text)}
    
label_dict = {
    "Aspect de pleuro-pneumopathie droite": 1,
    "Aspect de pleuro-pneumopathie gauche": 2,
    "Aspect de pneumopathie doite plus marquée et excavée à gauche évocatrice d’une bacillose.": 3,
    "Aspect de pneumopathie droite plus marquée et excavée à droite évocatrice d’une bacillose.": 4,
    "Aspect de pneumopathie gauche plus marquée et excavée à droite évocatrice d’une bacillose.": 5,
    "Aspect de pneumopathie gauche plus marquée et excavée à gauche évocatrice d’une bacillose.": 6,
    "Aspect de pneumopathie para-hilo-basale droite": 7,
    "Epanchement plus important à droite.": 8,
    "Image de pneumopathie basale droite": 9,
    "Image de pneumopathie basale gauche": 10,
    "Image de pneumopathie droite.": 11,
    "Image de pneumopathie gauche": 12,
    "Image de pneumopathie lobaire inférieure doite de type interstitiel": 13,
    "Image de pneumopathie lobaire inférieure droit": 14,
    "Image de pneumopathie lobaire inférieure droite de type interstitiel": 15,
    "Image de pneumopathie lobaire inférieure gauche": 16,
    "Image de pneumopathie lobaire inférieure gauche de type interstitiel": 17,
    "Image de pneumopathie lobaire inférieure gauche de type interstitiel.": 18,
    "Lésions fibro-emphysémateuses rétractiles droites": 19,
    "Lésions fibro-emphysémateuses rétractiles gauches": 20,
    "bandes d’atélectasie basales droites.": 21,
    "bandes d’atélectasie basales gauche": 22,
    "pleurésie droite de grande abondance": 23,
    "pleurésie gauche de grande abondance": 24,
    "pneumopathie droite de type interstitiel": 25,
    "pneumopathie droite diffuse": 26,
    "pneumopathie gauche de type interstitiel": 27,
    "pneumopathie gauche diffuse": 28,
    "épanchement plus important à gauche": 29
}

class MIAAFDataset(torch.utils.data.Dataset):
    def __init__(self, root, transforms=None):
        self.root = root
        self.transforms = transforms
        self.files = sorted(os.listdir(os.path.join(root, "images")))

        for i in range(len(self.files)):
            self.files[i] = self.files[i].split(".")[0]
        self.label_dict = label_dict

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        # Load image from the hard disc.
        img = PIL.Image.open(os.path.join(self.root,
                                         "images/" + self.files[i] + ".jpg")).convert("RGB")
        # Load annotation file from the hard disc.
        ann = xml_to_dict(os.path.join(self.root,
                                       "annotations/" + self.files[i] + ".xml"))
        # The target is given as a dict.
        target = {}
        target["boxes"] = torch.as_tensor([[ann["x1"],
                                            ann["y1"],
                                            ann["x2"],
                                            ann["y2"]]],
                                   dtype = torch.float32)
        target["labels"]=torch.as_tensor([label_dict[ann["label"]]],
                                dtype = torch.int64)
        target["image_id"] = torch.as_tensor(i)
        # Apply any transforms to the data if required.
        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target
   
        