from tinygrad import Tensor, nn, Device
from tinygrad.nn.datasets import mnist
import numpy as np

class CNN:
    def __init__(self):
        self.l1 = nn.Conv2d(1, 32, 3)
        self.l2 = nn.Conv2d(32, 64, 3)
        self.l3 = nn.Linear(1600, 10)

    def __call__(self, x):
        x = self.l1(x).relu().max_pool2d(2)
        x = self.l2(x).relu().max_pool2d(2)
        x = x.reshape(x.shape[0], -1)
        return self.l3(x).log_softmax()

def load_weights(model, path="cnn_weights.npz"):
    w = np.load(path)
    model.l1.weight.assign(Tensor(w["l1.weight"]))
    model.l1.bias.assign(Tensor(w["l1.bias"]))
    model.l2.weight.assign(Tensor(w["l2.weight"]))
    model.l2.bias.assign(Tensor(w["l2.bias"]))
    model.l3.weight.assign(Tensor(w["l3.weight"]))
    model.l3.bias.assign(Tensor(w["l3.bias"]))
    print("✅ Poids chargés :", path)

def main():
    print("📟 Device utilisé :", Device.DEFAULT)

    _, _, Xtest, Ytest = mnist()
    Xtest = (Xtest / 255.0).reshape(Xtest.shape[0], 1, 28, 28)

    model = CNN()
    load_weights(model)

    Tensor.training = False

    logits = model(Xtest)
    preds = logits.argmax(axis=1)

    acc = (preds == Ytest).mean().item()
    print(f"\n🎯 Accuracy globale : {acc*100:.2f}%")

    print("\n📊 Accuracy par chiffre :")
    y_pred = preds.numpy().astype(int)
    y_true = Ytest.numpy().astype(int)
    for d in range(10):
        mask = (y_true == d)
        total = mask.sum()
        correct = (y_pred[mask] == y_true[mask]).sum()
        pct = (correct / total * 100) if total else 0.0
        print(f"{d} → {correct}/{total} = {pct:.2f}%")

if __name__ == "__main__":
    main()
