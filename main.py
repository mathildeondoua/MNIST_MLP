import yaml
import torch
import json
from training.trainer import Trainer

if __name__ == "__main__":
    with open("configs/default.yaml","r") as f:
        config = yaml.safe_load(f)

    trainer = Trainer(config)

    trainer.fit()

    # save the model
    torch.save(trainer.model.state_dict(), "artifacts/trained_model.pth")
    print("Model successfully saved")

    # save configuration
    with open("artifacts/config_used.json", "w") as f:
        json.dump(config, f, indent = 4)