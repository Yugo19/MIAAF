import torchvision.transforms as transforms
from torchvision.transforms import functional as F
from PIL import Image

def get_miaaf_transforms(train=True):
    if train:
        # Data transformations for training
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),  # Horizontally flip the image with a probability of 0.5
            transforms.RandomResizedCrop((640, 640), scale=(0.8, 1.0)),  # Randomly crop and resize the image
            transforms.ToTensor(),  # Convert the PIL Image to a Tensor
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # Normalize the image using ImageNet statistics
        ])
    else:
        # Data transformations for validation and testing
        transform = transforms.Compose([
            transforms.Resize((640, 640)),  # Resize the image to a fixed size
            transforms.ToTensor(),  # Convert the PIL Image to a Tensor
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # Normalize the image using ImageNet statistics
        ])

    # Define a function to apply the transform to both the image and bounding boxes
    def apply_transform(img, boxes):
        boxes = [F.to_tensor(box) for box in boxes]  # Convert each bounding box to a Tensor
        img, boxes = transform(img, boxes)  # Apply the transform to the image and bounding boxes
        return img, boxes

    return apply_transform
