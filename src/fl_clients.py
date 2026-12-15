from flwr.client import NumPyClient, ClientApp

from torch_snippets import Report
import torch
import torchvision
import numpy as np
from training import train_fasterrcnn
from training import evaluate
from collections import OrderedDict
from model import get_miaaf_model
from data_prepocessing import train_dl, val_dl, test_dl

# Define the Flower client class
model = get_miaaf_model(num_classes=29, feature_extraction=False)
class MIAAFClient(NumPyClient):
    def __init__(self, model, train_loader, vald_loader, test_loader, log, keys, device):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.vald_loader = vald_loader
        self.device = device
        self.log = log
        self.keys = keys

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.001, momentum=0.9, weight_decay=0.0005)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
        log = train_fasterrcnn(self.model, optimizer, scheduler, n_epochs=2, train_loader=self.train_loader, vald_loader=self.vald_loader, test_loader=self.test_loader, log=self.log, keys=self.keys, device=self.device)
        return self.get_parameters(config), len(self.train_loader), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        metrics, loss = evaluate(self.model, self.test_loader, self.device)
        return float(loss), len(self.test_loader), metrics


clients = []
for i in range(1):
    client = MIAAFClient(model, train_loader=train_dl, test_loader=test_dl, vald_loader=val_dl, log=None, keys=None, device="cpu",)
    clients.append(client.to_client())


def client_fn(cid: str):
    """Create and return an instance of Flower `Client`."""
    return MIAAFClient(model, train_loader=train_dl, vald_loader=val_dl, test_loader=test_dl, log=None, keys=None, device="cpu").to_client()

# Flower ClientApp
app = ClientApp(
    client_fn=clients[0],
)


# Legacy mode
if __name__ == "__main__":
    from flwr.client import start_client

    start_client(
        server_address="127.0.0.1:8080",
        client=clients[0],
    )