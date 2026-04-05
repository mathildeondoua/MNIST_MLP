from models.mlp import MLP
from data.mnist_dataset import MNISTDataModule
import torch.nn as nn
import torch

class Trainer:

    def __init__(self, config):
        # Device
        self.device_name = config["training"]["device"] # I made sure I added it in config
        self.device = torch.device(self.device_name)

        # Model
        self.model = MLP(config).to(self.device)

        # Data Module
        self.data_module = MNISTDataModule(config)
        self.data_module.setup()

        # Loaders
        self.train_loader = self.data_module.train_dataloader()
        self.test_loader = self.data_module.test_dataloader()

        # Training parameters
        self.lr = config["training"]["lr"]
        self.epochs = config["training"]["epochs"]
        self.batch_size = config["training"]["batch_size"]

        # Optimizer
        self.optimizer_name = config["training"]["optimizer"]
        optimizers = {"adam" : torch.optim.Adam}
        self.opt_class = optimizers[self.optimizer_name]
        self.optimizer = self.opt_class(self.model.parameters(),
                                        lr = self.lr)
        # Loss
        self.criterion = nn.CrossEntropyLoss()

    def train_one_epoch(self):
        self.model.train()

        running_accuracy = 0.0
        running_loss = 0.0
        running_total = 0

        for x_batch, y_batch in self.train_loader:
            # batch to device
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            # reset the gradients at each batch
            self.optimizer.zero_grad()

            # make predictions
            preds = self.model(x_batch)
            pred_labels = preds.argmax(dim=1)

            # backpropagate the error
            loss = self.criterion(preds, y_batch)
            loss.backward()
            self.optimizer.step()
            
            # metrics
            running_accuracy += (pred_labels == y_batch).float().sum().item()
            running_loss += loss.item()
            running_total += y_batch.size(0)
        return running_accuracy/running_total, running_loss/running_total
    
    def evaluate(self):
        # set the mode
        self.model.eval()

        running_accuracy, running_loss = 0.0, 0.0
        running_total = 0

        with torch.no_grad():
            for x_batch, y_batch in self.test_loader:
                # batch to device
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                # make predictions
                preds = self.model(x_batch)
                pred_labels = preds.argmax(dim = 1)
                loss = self.criterion(preds, y_batch)

                # metrics
                running_accuracy += (pred_labels == y_batch).float().sum().item()
                running_loss += loss.item()
                running_total += y_batch.size(0)
        return running_accuracy/running_total, running_loss/running_total
    
    def fit(self):
        print("Training...")
        for epoch in range(self.epochs):
            train_acc, train_loss = self.train_one_epoch()
            test_acc, test_loss = self.evaluate()
            print(f"Epoch {epoch+1}/{self.epochs}:")
            print(f"Train Mean Accuracy: {train_acc}, Test Mean Accuracy: {test_acc}")
            print(f"Train Mean Loss: {train_loss}, Test Mean Loss: {test_loss}")