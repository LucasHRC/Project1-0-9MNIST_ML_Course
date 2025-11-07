import torch
import torch.nn as nn
import numpy as np
import os
import onnx
from pathlib import Path

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Conv2d(1, 32, 3)
        self.l2 = nn.Conv2d(32, 64, 3)
        self.l3 = nn.Linear(1600, 10)
    
    def forward(self, x):
        x = torch.relu(self.l1(x))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.l2(x))
        x = torch.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        return self.l3(x)

script_dir = Path(__file__).parent

config = os.getenv("CONFIG", "config1")

weights_file = None
if config == "config1":
    possible_names = [
        script_dir / "cnn_weights_Config1.npz",
        script_dir / "cnn_weights_config1.npz",
        script_dir / "cnn_weights_CONFIG1.npz",
        script_dir / "cnn_weights.npz"
    ]
else:
    possible_names = [
        script_dir / f"cnn_weights_{config}.npz",
        script_dir / f"cnn_weights_{config.capitalize()}.npz",
        script_dir / f"cnn_weights_{config.upper()}.npz",
        script_dir / "cnn_weights.npz"
    ]

for name in possible_names:
    if name.exists():
        weights_file = name
        break

if weights_file is None or not weights_file.exists():
    print(f"❌ Erreur : Fichier de poids introuvable pour config '{config}'")
    print(f"   Fichiers disponibles :")
    for f in script_dir.glob("cnn_weights*.npz"):
        print(f"   - {f.name}")
    exit(1)

print(f"📦 Chargement des poids depuis : {weights_file.name}")

model = CNN()
w = np.load(weights_file)
model.l1.weight.data = torch.from_numpy(w["l1.weight"])
model.l1.bias.data = torch.from_numpy(w["l1.bias"])
model.l2.weight.data = torch.from_numpy(w["l2.weight"])
model.l2.bias.data = torch.from_numpy(w["l2.bias"])
model.l3.weight.data = torch.from_numpy(w["l3.weight"])
model.l3.bias.data = torch.from_numpy(w["l3.bias"])
model.eval()

models_dir = script_dir / "models"
models_dir.mkdir(exist_ok=True)

output_file = models_dir / f"cnn_{config}.onnx"
dummy_input = torch.randn(1, 1, 28, 28)
torch.onnx.export(
    model,
    dummy_input,
    str(output_file),
    input_names=['input'],
    output_names=['output'],
    opset_version=18,
    do_constant_folding=True
)

onnx_model = onnx.load(str(output_file))
onnx.save(onnx_model, str(output_file), save_as_external_data=False)
data_file = models_dir / f"cnn_{config}.onnx.data"
if data_file.exists():
    data_file.unlink()

print(f"✅ Exporté : {output_file}")
