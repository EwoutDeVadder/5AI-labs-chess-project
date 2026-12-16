import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from eval_DLagent import ClassificationLearner, NeuralNetworkClassificationModel

PAD = 12 * 64
N_VALID = int(np.load("X:\\Github\\5AI-labs-chess-project\\data\\DL_trainingdata\\10M_set\\n.npy"))  # the "saved ... positions" number from convert.py


def to_dense(idx):
    v = np.zeros(PAD + 1, np.float32)  # extra slot absorbs the PAD index
    v[idx] = 1.0
    return torch.from_numpy(v[:PAD])


class ChessData(Dataset):
    def __init__(self):
        self.train = np.memmap("X:\\Github\\5AI-labs-chess-project\\data\\DL_trainingdata\\10M_set\\train.bin", np.int16, "r").reshape(-1, 32)[:N_VALID]
        self.answer = np.memmap("X:\\Github\\5AI-labs-chess-project\\data\\DL_trainingdata\\10M_set\\answer.bin", np.float32, "r")[:N_VALID]

    def __len__(self):
        return len(self.answer)

    def __getitem__(self, i):
        return to_dense(np.array(self.train[i])), torch.tensor([float(self.answer[i])])


class Progress:
    """Wraps a DataLoader and prints a live progress line per epoch."""

    def __init__(self, loader, device, every=20):
        self.loader, self.device, self.every = loader, device, every
        self.epoch = 0

    def __len__(self):
        return len(self.loader)

    @property
    def dataset(self):  # the learner reads this
        return self.loader.dataset

    def __iter__(self):
        self.epoch += 1
        total = len(self.loader)
        start = time.time()
        for i, batch in enumerate(self.loader, 1):
            yield batch
            if i % self.every == 0 or i == total:
                elapsed = time.time() - start
                eta = elapsed / i * (total - i)
                info = f"[{self.device.type}]"
                if self.device.type == "cuda":
                    info += f" GPU mem {torch.cuda.memory_allocated() / 2**20:.0f} MB"
                    try:
                        info += f", util {torch.cuda.utilization()}%"
                    except Exception:
                        pass  # needs: pip install nvidia-ml-py
                print(f"\repoch {self.epoch}  {100 * i / total:5.1f}%  "
                      f"batch {i}/{total}  ETA {eta:.0f}s  {info}   ",
                      end="", flush=True)
        print()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    print(f"Training on GPU: {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: training on CPU (this PyTorch build cannot see a GPU)")

train_set, valid_set = random_split(ChessData(), [0.99, 0.01])
net = NeuralNetworkClassificationModel()
learner = ClassificationLearner(net, torch.nn.BCEWithLogitsLoss(),
                                torch.optim.Adam(net.parameters(), lr=1e-3))
learner.train(Progress(DataLoader(train_set, batch_size=8192, shuffle=True), device),
              DataLoader(valid_set, batch_size=8192),
              epochs=20,
              device=device)