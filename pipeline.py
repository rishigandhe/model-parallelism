# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
# pyrefly: ignore [missing-import]
import torchvision
# pyrefly: ignore [missing-import]
import torchvision.transforms as transforms
import multiprocessing


class stage1(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 256)
        self.layer2 = nn.Linear(256, 128)

    def forward(self, x):
        x = x.view(-1, 784)
        x = self.layer1(x)
        x = torch.relu(x)
        x = self.layer2(x)
        x = torch.relu(x)
        return x


class stage2(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer3 = nn.Linear(128, 64)
        self.layer4 = nn.Linear(64, 32)

    def forward(self, x):
        x = self.layer3(x)
        x = torch.relu(x)
        x = self.layer4(x)
        x = torch.relu(x)
        return x


class stage3(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer5 = nn.Linear(32, 16)
        self.layer6 = nn.Linear(16, 10)

    def forward(self, x):
        x = self.layer5(x)
        x = torch.relu(x)
        x = self.layer6(x)
        return x


NUM_MICROBATCHES = 4
NUM_EPOCHS = 10
BATCH_SIZE = 50
TEST_BATCH_SIZE = 1000


def runstage1(fq12, bq12):
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, transform=transforms.ToTensor(), download=False
    )
    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )

    model = stage1()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(NUM_EPOCHS):
        chunk = []
        for x, y in train_loader:
            chunk.append((x, y))
            if len(chunk) == NUM_MICROBATCHES:
                optimizer.zero_grad()
                saved_predictions = []
                for x, y in chunk:
                    prediction = model(x)
                    saved_predictions.append(prediction)
                    fq12.put((prediction.detach(), y))
                for prediction in saved_predictions:
                    gradient = bq12.get()
                    prediction.backward(gradient)
                optimizer.step()
                chunk = []

    torch.save(model.state_dict(), 'stage1.pth')


def runstage2(fq12, bq12, fq23, bq23, num_batches):
    model = stage2()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(NUM_EPOCHS):
        chunk = []
        for _ in range(num_batches):
            activation, y = fq12.get()
            chunk.append((activation, y))
            if len(chunk) == NUM_MICROBATCHES:
                optimizer.zero_grad()
                saved = []  # (activation, prediction, y)
                for activation, y in chunk:
                    activation.requires_grad_(True)
                    prediction = model(activation)
                    saved.append((activation, prediction, y))
                    fq23.put((prediction.detach(), y))
                for activation, prediction, y in saved:
                    gradient = bq23.get()
                    prediction.backward(gradient)
                    bq12.put(activation.grad)
                optimizer.step()
                chunk = []

    torch.save(model.state_dict(), 'stage2.pth')


def runstage3(fq23, bq23, num_batches):
    model = stage3()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(NUM_EPOCHS):
        chunk = []
        last_loss = None
        for _ in range(num_batches):
            chunk.append(fq23.get())
            if len(chunk) == NUM_MICROBATCHES:
                optimizer.zero_grad()
                saved = []
                for activation, y in chunk:
                    activation.requires_grad_(True)
                    prediction = model(activation)
                    saved.append((activation, prediction, y))
                for activation, prediction, y in saved:
                    l = loss_fn(prediction, y) / NUM_MICROBATCHES
                    l.backward()
                    bq23.put(activation.grad)
                    last_loss = l * NUM_MICROBATCHES
                optimizer.step()
                chunk = []

        if last_loss is not None:
            print(f"Epoch {epoch} loss: {last_loss.item():.4f}")

    torch.save(model.state_dict(), 'stage3.pth')


def teststage1(fq12):
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, transform=transforms.ToTensor(), download=False
    )
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset, batch_size=TEST_BATCH_SIZE, shuffle=False
    )

    model = stage1()
    model.load_state_dict(torch.load('stage1.pth', weights_only=True))
    model.eval()
    with torch.no_grad():
        for x, y in test_loader:
            prediction = model(x)
            fq12.put((prediction, y))


def teststage2(fq12, fq23, num_batches):
    model = stage2()
    model.load_state_dict(torch.load('stage2.pth', weights_only=True))
    model.eval()
    with torch.no_grad():
        for _ in range(num_batches):
            activation, y = fq12.get()
            prediction = model(activation)
            fq23.put((prediction, y))


def teststage3(fq23, num_batches):
    model = stage3()
    model.load_state_dict(torch.load('stage3.pth', weights_only=True))
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for _ in range(num_batches):
            activation, y = fq23.get()
            prediction = model(activation)
            predicted_class = torch.argmax(prediction, dim=1)
            correct += (predicted_class == y).sum().item()
            total += y.size(0)

    accuracy = 100 * correct / total
    print(f"Final Test Accuracy: {accuracy:.2f}%")


if __name__ == '__main__':
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, transform=transforms.ToTensor(), download=True
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, transform=transforms.ToTensor(), download=True
    )

    num_batches = len(train_dataset) // BATCH_SIZE
    assert num_batches % NUM_MICROBATCHES == 0, (
        f"num_batches ({num_batches}) must be divisible by NUM_MICROBATCHES ({NUM_MICROBATCHES})"
    )
    num_test_batches = len(test_dataset) // TEST_BATCH_SIZE

    print("--- Starting Pipeline Training ---")
    fq12 = multiprocessing.Queue()
    bq12 = multiprocessing.Queue()
    fq23 = multiprocessing.Queue()
    bq23 = multiprocessing.Queue()

    stage1process = multiprocessing.Process(target=runstage1, args=(fq12, bq12))
    stage2process = multiprocessing.Process(target=runstage2, args=(fq12, bq12, fq23, bq23, num_batches))
    stage3process = multiprocessing.Process(target=runstage3, args=(fq23, bq23, num_batches))

    stage1process.start()
    stage2process.start()
    stage3process.start()

    stage1process.join()
    stage2process.join()
    stage3process.join()

    print("--- Starting Pipeline Testing ---")
    test_fq12 = multiprocessing.Queue()
    test_fq23 = multiprocessing.Queue()

    test_stage1process = multiprocessing.Process(target=teststage1, args=(test_fq12,))
    test_stage2process = multiprocessing.Process(target=teststage2, args=(test_fq12, test_fq23, num_test_batches))
    test_stage3process = multiprocessing.Process(target=teststage3, args=(test_fq23, num_test_batches))

    test_stage1process.start()
    test_stage2process.start()
    test_stage3process.start()

    test_stage1process.join()
    test_stage2process.join()
    test_stage3process.join()