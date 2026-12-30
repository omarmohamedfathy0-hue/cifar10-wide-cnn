"""Run local inference using a trusted checkpoint. No weights are downloaded."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms

DEFAULT_WEIGHTS = Path("runs/wider-cnn.pt")
PREPROCESS = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3),
])
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


class WiderCNN(nn.Module):
    def __init__(self):
        super(WiderCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(128)
        self.conv2 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(256)
        self.conv3 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(512)
        self.conv4 = nn.Conv2d(512, 1024, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(1024)

        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()

        self.fc1 = nn.Linear(1024 * 2 * 2, 512)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = self.pool(self.relu(self.bn4(self.conv4(x))))
        x = x.flatten(1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def load_predictor(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Train the notebook or provide --weights.")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    labels, state = CLASSES, saved
    model = WiderCNN()
    model.load_state_dict(state)
    model.eval()

    @torch.inference_mode()
    def predict(image):
        if image is None:
            return {}
        tensor = PREPROCESS(image.convert("RGB")).unsqueeze(0)
        scores = model(tensor)[0].softmax(dim=0)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite output. Check the supplied weights.")
        return dict(zip(labels, scores.tolist(), strict=True))

    return predict


def build_interface(predictor):
    import gradio as gr

    return gr.Interface(
        fn=predictor,
        inputs=gr.Image(type="pil", label="Test image"),
        outputs=gr.Label(num_top_classes=3, label="Top three model scores"),
        title="CIFAR-10 image classifier",
        description="Images are resized to 32 × 32 pixels. The model always chooses among ten categories.",
        flagging_mode="never",
        analytics_enabled=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    demo = build_interface(load_predictor(args.weights))
    demo.launch(server_name="127.0.0.1", share=False)
