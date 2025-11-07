from tinygrad import Tensor, nn, Device
from tinygrad.nn.datasets import mnist
from tinygrad.nn.state import get_state_dict
import numpy as np
import time

class CNN:
    def __init__(self):
        self.l1 = nn.Conv2d(1, 32, kernel_size=(3,3))
        self.l2 = nn.Conv2d(32, 64, kernel_size=(3,3))
        self.l3 = nn.Linear(1600, 10)

    def __call__(self, x: Tensor) -> Tensor:
        x = self.l1(x).relu().max_pool2d((2,2))
        x = self.l2(x).relu().max_pool2d((2,2))
        x = x.flatten(1)
        x = x.dropout(0.3)
        return self.l3(x)

def main():
    print("📟 Device :", Device.DEFAULT)

    X_train, Y_train, X_test, Y_test = mnist()
    print("Shapes :", X_train.shape, Y_train.shape, X_test.shape, Y_test.shape)

    X_train = X_train / 255.0
    X_test  = X_test  / 255.0

    model = CNN()
    optim = nn.optim.Adam(nn.state.get_parameters(model), lr=0.001)

    BATCH = 128
    STEPS = 1000
    PRINT_EVERY = 100

    def train_step():
        Tensor.training = True
        idx = Tensor.randint(BATCH, high=X_train.shape[0])
        X, Y = X_train[idx], Y_train[idx]
        optim.zero_grad()
        logits = model(X)
        loss = logits.sparse_categorical_crossentropy(Y).backward()
        optim.step()
        return loss

    t0 = time.time()
    for step in range(1, STEPS+1):
        loss = train_step()
        if step % PRINT_EVERY == 0:
            Tensor.training = False
            acc = (model(X_test).argmax(axis=1) == Y_test).mean().item()
            dt = time.time() - t0
            print(f"Step {step:4d}/{STEPS} | Loss={loss.item():.3f} | Acc={acc*100:.2f}% | {dt:.1f}s")

    state = get_state_dict(model)
    state_np = {k: v.numpy().astype(np.float32, copy=False) for k, v in state.items()}
    np.savez("cnn_weights.npz", **state_np)
    print("💾 Poids sauvegardés -> cnn_weights.npz")

if __name__ == "__main__":
    main()
