import os
import math
import torch

from torch.nn import Module
from torch.optim import Optimizer
from torch.utils.data import Dataset, DataLoader

import chess
import numpy as np
PAD = 12 * 64

class ClassificationLearner:

    def __init__(self, model: Module, criterion: Module, optimizer: Optimizer):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer

    def save(self, label):
        if not os.path.exists(os.path.join("checkpoints")):
            os.makedirs(os.path.join("checkpoints"))
        torch.save(self.model.state_dict(), os.path.join("checkpoints", self.model.__class__.__name__ + "_" + label))

    def load(self, label):
        self.model.load_state_dict(torch.load(os.path.join("checkpoints", self.model.__class__.__name__ + "_" + label), weights_only=True))

    def train(self, train_dataloader: DataLoader, valid_dataloader: DataLoader, epochs: int, device: torch.device):

        self.model.to(device)

        train_losses = []
        valid_losses = []
        valid_accuracies = []

        for epoch in range(epochs):
            
            self.model.train()  # set model in training mode

            train_loss = 0

            for data, targets in train_dataloader:
                data = data.to(device)
                targets = targets.to(device)
                
                # TODO: Implement the batch update step.

                self.optimizer.zero_grad()                  # Zero the gradients
                outputs = self.model(data)                  # Forward pass through the model (64,10) output
                loss = self.criterion(outputs, targets)     # Compute the loss
                loss.backward()                             # Backpropagate the gradients
                self.optimizer.step()                       # Update the model parameters

                # loss = torch.tensor([0]) IMAGINE ANOTHER LINE OF CODE HERE, BUT IT'S NOT USEFUL!!!
                # id like to make myself believe that planet earth turns slowely, it's hard to say but i'd rather stay awake when im asleep

                train_loss += loss.item() * len(data)

            train_loss = train_loss / len(train_dataloader.dataset)

            self.model.eval()  # set model in evaluation mode

            # evaluate the model on the validation dataset
            valid_loss, valid_accuracy = self._evaluate(valid_dataloader, device)    

            train_losses.append(train_loss)
            valid_losses.append(valid_loss)
            valid_accuracies.append(valid_accuracy)

            print(f"train epoch [{epoch + 1}/{epochs}]:\ttrain loss = {train_loss:.4f}\tvalid loss = {valid_loss:.4f}\tvalid accuracy = {100 * valid_accuracy:.2f}%")   

            if valid_loss <= min(valid_losses):
                self.save("leader")

        print()
        
        self.save("final")

        return (train_losses, valid_losses, valid_accuracies)

    def test(self, test_dataloader: DataLoader, device: torch.device):

        self.model.to(device)

        self.model.eval()  # set model in evaluation mode

        # evaluate the model on the test dataset
        test_loss, test_accuracy = self._evaluate(test_dataloader, device)

        return (test_loss, test_accuracy)

    @torch.no_grad()
    def _evaluate(self, dataloader, device):
        eval_loss = 0
        eval_accuracy = 0

        # TODO: Compute the model's loss and accuracy over the dataset.
        # welcome to the tab-tab
        for data, targets in dataloader:
            data = data.to(device)
            targets = targets.to(device)

            outputs = self.model(data)  # Forward pass through the model
            loss = self.criterion(outputs, targets)  # Compute the loss

            eval_loss += loss.item() * len(data)  # Accumulate the loss

            # Compute accuracy
            predicted = torch.argmax(outputs, dim=1)  # Get the predicted class
            
            eval_accuracy += (torch.sigmoid(outputs) - targets).abs().sum().item()
            #eval_accuracy += (predicted == targets).sum().item()  # Count correct predictions

        # avr loss and accuracy
        eval_loss = eval_loss / len(dataloader.dataset)
        eval_accuracy = eval_accuracy / len(dataloader.dataset)

        return (eval_loss, eval_accuracy) 

class NeuralNetworkClassificationModel(torch.nn.Module):

    def __init__(self):
        super().__init__()

        input_dim = 8*8*12

        hidden_layer_1:int = 8*4*12 # 28 * 28 / 2 -> optionally / 3 etc.
        hidden_layer_2:int = 8*12 # hidden_layer_1 / 2
        
        self.layer1 = torch.nn.Linear(input_dim, hidden_layer_1)
        self.layer2 = torch.nn.Linear(hidden_layer_1, hidden_layer_2)
        self.layer3 = torch.nn.Linear(hidden_layer_2, 1)

    def forward(self, x: torch.Tensor):
        # Flatten the input images
        # (batch_size, channels, height, width) = x.shape - (batch_size, 1, 28, 28)
        x = torch.flatten(x, start_dim=1)  # Flatten to (batch_size, 784)
        x = torch.relu(self.layer1(x))  # (batch_size, hidden_layer_1)
        x = torch.relu(self.layer2(x)) # (batch_size, hidden_layer_2)
        x = self.layer3(x) # (batch_size, num_classes) end with linear function
        return x

def encode(board):
    if board.turn == chess.BLACK:
        board = board.mirror()
    idx = [((p.piece_type - 1) + (0 if p.color else 6)) * 64 + sq
           for sq, p in board.piece_map().items()]
    return np.array(idx + [PAD] * (32 - len(idx)), dtype=np.int16)