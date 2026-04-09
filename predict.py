import torch
from torchvision import models
from app.utils.preprocessing import preprocess_image

def load_classifier():
    model = models.resnet18()
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load("models/classifier.pth", map_location="cpu"))
    model.eval()
    return model

def predict(image_path):
    model = load_classifier()
    img = preprocess_image(image_path)
    img_tensor = torch.tensor(img).float()

    with torch.no_grad():
        output = model(img_tensor)
        _, pred = torch.max(output, 1)

    return "Abnormal" if pred.item() == 1 else "Normal"