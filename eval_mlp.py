from tinygrad import Device, Tensor
from tinygrad.nn.datasets import mnist
import numpy as np
from train_mlp import MLP

def main():
    print("📟 Device utilisé :", Device.DEFAULT)

    _, _, Xtest, Ytest = mnist()
    Xtest = Xtest.reshape(Xtest.shape[0], -1) / 255.0

    model = MLP()

    w = np.load("mlp_weights.npz")
    model.l1.weight.assign(Tensor(w["l1.weight"]))
    model.l1.bias.assign(  Tensor(w["l1.bias"]))
    model.l2.weight.assign(Tensor(w["l2.weight"]))
    model.l2.bias.assign(  Tensor(w["l2.bias"]))
    print("✅ Poids chargés avec succès")

    Tensor.training = False

    logits = model(Xtest)
    preds = logits.argmax(axis=1)

    acc = (preds == Ytest).mean().item()
    print(f"\n🎯 Accuracy test : {acc*100:.2f}%")

    y_pred = preds.numpy().astype(int)
    y_true = Ytest.numpy().astype(int)
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    print("\n📊 Matrice de confusion (0 à 9) :")
    for i in range(10):
        print(f"{i}: {cm[i]}")

    print("\n📊 Résumé par chiffre :")
    for i in range(10):
        total = cm[i].sum()
        correct = cm[i, i]
        acc_i = (correct / total) * 100 if total > 0 else 0.0
        print(f"{i} → {correct}/{total} corrects, soit {acc_i:.2f}%")

if __name__ == "__main__":
    main()
