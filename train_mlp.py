from tinygrad import Tensor, nn, Device
from tinygrad.nn.datasets import mnist
from tinygrad.nn.state import get_state_dict
import numpy as np

class MLP:
    def __init__(self):
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def __call__(self, x: Tensor):
        return self.l2(self.l1(x).relu())

def main():
    print("📟 Device utilisé :", Device.DEFAULT)

    Xtrain, Ytrain, Xtest, Ytest = mnist()
    print("Taille des datasets :", Xtrain.shape, Ytrain.shape, Xtest.shape, Ytest.shape)

    Xtrain = Xtrain.reshape(Xtrain.shape[0], -1) / 255.0
    Xtest  = Xtest.reshape(Xtest.shape[0], -1) / 255.0

    model = MLP()
    optim = nn.optim.Adam(nn.state.get_parameters(model), lr=0.001)
    batch_size = 64

    def step():
        Tensor.training = True
        idx = Tensor.randint(batch_size, high=Xtrain.shape[0])
        X, Y = Xtrain[idx], Ytrain[idx]
        optim.zero_grad()
        loss = model(X).sparse_categorical_crossentropy(Y).backward()
        optim.step()
        return loss

    STEPS = 1000
    for i in range(STEPS):
        loss = step()
        if (i+1) % 100 == 0:
            Tensor.training = False
            acc = (model(Xtest).argmax(axis=1) == Ytest).mean().item()
            print(f"Step {i+1}/{STEPS}, Loss={loss.item():.3f}, Accuracy={acc*100:.2f}%")

    state_tensors = get_state_dict(model)
    state_np = {k: v.numpy().astype(np.float32, copy=False) for k, v in state_tensors.items()}
    np.savez("mlp_weights.npz", **state_np)
    print("💾 Poids sauvegardés → mlp_weights.npz")

if __name__ == "__main__":
    main()
