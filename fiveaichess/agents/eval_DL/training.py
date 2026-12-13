import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from common import NeuralNetworkClassificationModel, to_dense
from learner import ClassificationLearner


class ChessData(Dataset):
    def __init__(self):
        self.train = np.memmap("train.bin", np.int16, "r").reshape(-1, 32)
        self.answer = np.memmap("test.bin", np.float32, "r")

    def __len__(self):
        return len(self.answer)

    def __getitem__(self, i):
        return to_dense(np.array(self.train[i])), torch.tensor(float(self.y[i]))


train_set, valid_set = random_split(ChessData(), [0.99, 0.01])
net = NeuralNetworkClassificationModel()
learner = ClassificationLearner(net, torch.nn.BCEWithLogitsLoss(),
                                torch.optim.Adam(net.parameters(), lr=1e-3))
learner.train(DataLoader(train_set, batch_size=8192, shuffle=True),
              DataLoader(valid_set, batch_size=8192),
              epochs=20,
              device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))