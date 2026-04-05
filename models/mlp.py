import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):

    def __init__(self, config):
        super(MLP,self).__init__()

        # model config
        self.input_size = config["model"]["input_size"]
        self.hidden_sizes = config["model"]["hidden_sizes"]
        self.activation_name = config["model"]["activation"]
        self.output_size = config["model"]["output_size"]

        # layers
        self.layers = nn.ModuleList()

        input_dim = self.input_size
        for hidden_dim in self.hidden_sizes:
            self.layers.append(nn.Linear(input_dim, hidden_dim))
            input_dim = hidden_dim

        self.output_layer = nn.Linear(input_dim, self.output_size)

        # activation layers
        activations = {"relu" : nn.ReLU()}

        self.activation = activations[self.activation_name]

    def forward(self,x):
        for layer in self.layers:
            x = self.activation(layer(x))
        x = self.output_layer(x)
        return x

if __name__ == "__main__":
    import yaml

    with open("../configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)

    dummy = torch.randn(64, 28*28)
    model = MLP(config = config)
    output = model(dummy)
    print(output.shape)
