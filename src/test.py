from data_prepocessing import *
from model import get_miaaf_model
from inference import *

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model = get_miaaf_model(num_classes = 29, feature_extraction = True)
model.load_state_dict(torch.load("miaaf.pth"))
model.to(device)  # move the model to the desired device (CPU/GPU)

images, predictions = predict(model, test_dl, device)

img_index = 0
boxes, labels, scores = decode_prediction(predictions[img_index])
print(boxes)
fig, ax = plt.subplots(figsize = [5, 5])
ax.imshow(images[img_index].permute(1, 2, 0).numpy())
for i, b in enumerate(boxes):
    rect = patches.Rectangle(b[:2].astype(int),
                             (b[2] - b[0]).astype(int),
                             (b[3] - b[1]).astype(int),
                             linewidth = 1,
                             edgecolor = "r",
                             facecolor = "none")
    ax.add_patch(rect)
    ax.text(b[0].astype(int),
            b[1].astype(int) - 5,
            "{} : {:.3f}".format(reverse_label_dict[labels[i]],
            scores[i]), color = "r")
plt.show()