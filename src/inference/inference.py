import torch
from PIL import Image
from torchvision.transforms import functional as F
from model import get_miaaf_model

def test_saved_model(model_path, image_path, device):
    # Load the saved model
    model = get_miaaf_model(num_classes=26)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Load the test image
    img = Image.open(image_path).convert('RGB')
    img_tensor = F.to_tensor(img)
    img_tensor = img_tensor.unsqueeze(0).to(device)

    # Get model predictions
    with torch.no_grad():
        outputs = model(img_tensor)

    # Process the model outputs
    boxes = outputs[0]['boxes'].detach().cpu().numpy()
    labels = outputs[0]['labels'].detach().cpu().numpy()
    scores = outputs[0]['scores'].detach().cpu().numpy()

    # Apply a score threshold (e.g., 0.5)
    keep_indices = scores >= 0.5
    boxes = boxes[keep_indices]
    labels = labels[keep_indices]
    scores = scores[keep_indices]

    # Print the predictions
    for box, label, score in zip(boxes, labels, scores):
        print(f"Class: {label}, Score: {score}, Bounding Box: {box.tolist()}")

    return boxes, labels, scores
