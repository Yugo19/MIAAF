import torch
import torchvision.transforms.functional as F
import torchvision.transforms.transforms as T

class Compose:
    """
    Composes several torchvision image transforms 
    as a sequence of transformations.
    Inputs
        transforms: list
            List of torchvision image transformations.
    Returns
        image: tensor
        target: dict
    """
    def __init__(self, transforms = []):
        self.transforms = transforms    # __call__ sequentially performs the image transformations on
    # the input image, and returns the augmented image.
    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)        
        
        return image, target
    
    
class ToTensor(torch.nn.Module):
    """
    Converts a PIL image into a torch tensor.
    Inputs
        image: PIL Image
        target: dict
    Returns
        image: tensor
        target: dict
    """
    def forward(self, image, target = None):
        image = F.pil_to_tensor(image)
        image = F.convert_image_dtype(image)        
        return image, target


class RandomHorizontalFlip:
    """
    Randomly flips an image horizontally.
    Inputs
        p: float
            Probability of flipping the image.
    """
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, boxes):
        if torch.rand(1) < self.p:
            img = F.hflip(img)
            width = img.shape[-1]
            flipped_boxes = boxes.clone()
            flipped_boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
            return img, flipped_boxes
        return img, boxes

def apply_transform(img, boxes, transforms):
    """
    Applies transformations to the image and bounding boxes.
    """
    for transform in transforms:
        img, boxes = transform(img, boxes)
    return img, boxes



def get_miaaf_transforms(train):
    """
    Transforms a PIL Image into a torch tensor, and performs
    random horizontal flipping of the image if training a model.
    Inputs
        train: bool
            Flag indicating whether model training will occur.
    Returns
        transform: callable
            Transformation function that takes in an image and target boxes.
    """
    transforms = []
    
    # ToTensor is applied to all images.
    transforms.append(ToTensor())
    
    # The following transforms are applied only to the train set.
    if train:
        transforms.append(RandomHorizontalFlip(0.5))
        # Other transforms can be added here later on.    
    
    return lambda img, boxes: apply_transform(img, boxes, transforms)