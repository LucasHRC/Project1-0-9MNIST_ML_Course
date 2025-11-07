import torch
import torch.nn as nn
import numpy as np
import os
import onnx
from pathlib import Path

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)
    
    def forward(self, x):
        return self.l2(torch.relu(self.l1(x)))

script_dir = Path(__file__).parent

config = os.getenv("CONFIG", "config1")

weights_file = None
possible_names = [
    script_dir / f"mlp_weights_{config}.npz",
    script_dir / f"mlp_weights_{config.capitalize()}.npz",
    script_dir / f"mlp_weights_{config.upper()}.npz",
    script_dir / "mlp_weights.npz"
]

for name in possible_names:
    if name.exists():
        weights_file = name
        break

if weights_file is None or not weights_file.exists():
    print(f"❌ Erreur : Fichier de poids introuvable pour config '{config}'")
    print(f"   Fichiers disponibles :")
    for f in script_dir.glob("mlp_weights*.npz"):
        print(f"   - {f.name}")
    exit(1)

print(f"📦 Chargement des poids depuis : {weights_file.name}")

model = MLP()
w = np.load(weights_file)
model.l1.weight.data = torch.from_numpy(w["l1.weight"])
model.l1.bias.data = torch.from_numpy(w["l1.bias"])
model.l2.weight.data = torch.from_numpy(w["l2.weight"])
model.l2.bias.data = torch.from_numpy(w["l2.bias"])
model.eval()

models_dir = script_dir / "models"
models_dir.mkdir(exist_ok=True)

output_file = models_dir / f"mlp_{config}.onnx"
dummy_input = torch.randn(1, 784)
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
data_file = models_dir / f"mlp_{config}.onnx.data"
if data_file.exists():
    data_file.unlink()

print(f"✅ Exporté : {output_file}")
