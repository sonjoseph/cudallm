'''
Verifies numpy output of each layer matches pytorch behavior

Both networks start from data/initial_weights.pth, which is written by
pytorch/train.py. That script overwrites the file whenever it is run or
imported, so the PyTorch network is rebuilt here instead of imported.
'''
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BATCH_SIZE = 8
LEARNING_RATE = 0.01
TRAIN_STEPS = 100

# Load numpy/train.py by path, since "import numpy" finds the real library
spec = importlib.util.spec_from_file_location("np_train", HERE / "numpy" / "train.py")
np_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(np_train)

weights = torch.load(HERE.parent / "data" / "initial_weights.pth",
                     map_location="cpu", weights_only=True)


def make_networks():
    '''Build a numpy and a PyTorch (CPU) network with the same initial weights'''
    # numpy network: transpose the weights, since PyTorch stores (out, in)
    net = np_train.NeuralNetwork(784, 256, 10)
    net.weights1 = weights["fc1.weight"].numpy().copy().T
    net.bias1 = weights["fc1.bias"].numpy().copy().reshape(1, -1)
    net.weights2 = weights["fc2.weight"].numpy().copy().T
    net.bias2 = weights["fc2.bias"].numpy().copy().reshape(1, -1)

    model = nn.Module()
    model.fc1 = nn.Linear(784, 256)
    model.fc2 = nn.Linear(256, 10)
    model.load_state_dict(weights)
    return net, model


def get_batch(step):
    '''Return one training batch as numpy arrays'''
    batch = slice(step * BATCH_SIZE, (step + 1) * BATCH_SIZE)
    return np_train.X_train[batch], np_train.y_train[batch]


def torch_forward(model, x):
    '''PyTorch forward pass, returning every intermediate output'''
    fc1 = model.fc1(torch.from_numpy(x).flatten(1))
    relu = F.relu(fc1)
    return fc1, relu, model.fc2(relu)


def output_gradient(logits, y):
    '''Gradient of the loss w.r.t. the logits, same formula as numpy train_timed'''
    one_hot = np.zeros_like(logits)
    one_hot[np.arange(len(y)), y] = 1
    return (np_train.softmax(logits) - one_hot) / len(y)


def check(name, actual, expected, atol=1e-5):
    '''Compare a numpy result to a PyTorch tensor, raising if they differ'''
    expected = expected.detach().numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=atol, err_msg=name)
    print(f"OK  {name:<22} max diff {np.abs(actual - expected).max():.2e}")


def verifyForward():
    '''Check the output of each layer and the loss'''
    net, model = make_networks()
    x, y = get_batch(0)

    logits, (_, fc1, relu) = net.forward(x)
    t_fc1, t_relu, t_logits = torch_forward(model, x)

    check("fc1 output", fc1, t_fc1)
    check("relu output", relu, t_relu)
    check("fc2 output", logits, t_logits)
    check("softmax", np_train.softmax(logits), F.softmax(t_logits, dim=1))
    check("loss", np_train.cross_entropy_loss(logits, y),
          F.cross_entropy(t_logits, torch.from_numpy(y).long()))


def verifyBackward():
    '''Check the gradients against PyTorch autograd'''
    net, model = make_networks()
    x, y = get_batch(0)

    logits, cache = net.forward(x)
    grad_w1, grad_b1, grad_w2, grad_b2 = net.backward(output_gradient(logits, y), cache)

    t_logits = torch_forward(model, x)[-1]
    F.cross_entropy(t_logits, torch.from_numpy(y).long()).backward()

    check("fc2 weight gradient", grad_w2, model.fc2.weight.grad.T)
    check("fc2 bias gradient", grad_b2, model.fc2.bias.grad.reshape(1, -1))
    check("fc1 weight gradient", grad_w1, model.fc1.weight.grad.T)
    check("fc1 bias gradient", grad_b1, model.fc1.bias.grad.reshape(1, -1))


def verifyTraining():
    '''Check the weights still match after several SGD steps'''
    net, model = make_networks()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)

    for step in range(TRAIN_STEPS):
        x, y = get_batch(step)

        logits, cache = net.forward(x)
        grads = net.backward(output_gradient(logits, y), cache)
        net.update_weights(*grads, LEARNING_RATE)

        optimizer.zero_grad()
        F.cross_entropy(torch_forward(model, x)[-1], torch.from_numpy(y).long()).backward()
        optimizer.step()

    # Looser tolerance, since float32 rounding differences build up each step
    check("trained fc1 weights", net.weights1, model.fc1.weight.T, atol=1e-4)
    check("trained fc1 bias", net.bias1, model.fc1.bias.reshape(1, -1), atol=1e-4)
    check("trained fc2 weights", net.weights2, model.fc2.weight.T, atol=1e-4)
    check("trained fc2 bias", net.bias2, model.fc2.bias.reshape(1, -1), atol=1e-4)


if __name__ == "__main__":
    print("Forward pass")
    verifyForward()
    print("\nBackward pass")
    verifyBackward()
    print(f"\nAfter {TRAIN_STEPS} training steps")
    verifyTraining()
    print("\nAll checks passed")
