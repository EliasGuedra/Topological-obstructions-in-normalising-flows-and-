import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


from datetime import datetime
import os
import sys
import pathlib as pl
import numpy as np
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.cli import LightningArgumentParser
from lightning.pytorch.callbacks import RichModelSummary, RichProgressBar, ModelCheckpoint, Callback, EarlyStopping

import TONF
from TONF.data import CustomDataModule, read_hepmass_csv
from TONF.model import MixturePrior, NormalizingFlowNDModule
from TONF.utils import  args_to_flat_dict
from TONF.evaluation import full_report_plot
import torch
import torchvision.utils as vutils
import torch.distributions as D


import pandas as pd

if "LOG_PATH" in os.environ:
    os.makedirs(os.path.dirname(os.environ["LOG_PATH"]), exist_ok=True)
    log = open(os.environ["LOG_PATH"], "a")
    sys.stdout = log
    sys.stderr = log


def monte_carlo_entropy(x_samples, density_fn):
    p_vals = density_fn(x_samples)
    eps = 1e-12
    p_vals = torch.clip(p_vals, eps, None)
    H = -torch.mean(torch.log(p_vals))
    return H


class FullReportCallback(Callback):
    def __init__(self, enabled, save_path, data, device, line=False):
        super().__init__()
        self.enabled = enabled
        self.save_path = save_path
        self.data = data
        self.device = device
        self.line = line

    def on_train_epoch_end(self, trainer, pl_module):
        if self.enabled:
            # Ensure the directory exists
            if self.save_path and not os.path.exists(self.save_path):
                os.makedirs(self.save_path, exist_ok=True)
            epoch = trainer.current_epoch
            file_name = f"FR_{epoch}"
            full_report_plot(pl_module, self.data, self.device, save_path=self.save_path, file_name=file_name, line=self.line)




def main(args):
    N = 28
    args.data.data = read_hepmass_csv("/Users/eliasguedra/Downloads/hepmass/all_train.csv", num_samples=20_000)
    dm      = CustomDataModule(**vars(args.data))

    #Sample well placed means from the data distribution.
    well_placed_means = args.data.data[torch.randperm(args.data.data.size(0))[:20]]
    
    means_z_dist = well_placed_means

    args.LRmodel.z_dist = MixturePrior(means_init = means_z_dist)
    args.LRmodel.dim = N

    LRmodel = NormalizingFlowNDModule(**vars(args.LRmodel))

    args.run_name = f"Hola"

    args.trainer.callbacks = [
        RichModelSummary(max_depth=2),
        RichProgressBar(),
        ModelCheckpoint(
            monitor="val/loss",
            dirpath=f"/Users/eliasguedra/Documents/GitHub/Topological-obstructions-in-normalising-flows-and-/Checkpoints/{args.run_name}",
            mode="min",
            save_last=True,
            filename="epoch={epoch}-val_loss={val/loss:.4f}-standard_data-nobridge",
            auto_insert_metric_name=False,
        ),
        EarlyStopping(
        monitor="val/loss",
        patience=20,
        mode="min",
        verbose=True
        ),
    ]

    trainer = Trainer(**vars(args.trainer))
    print("Starting training...")
    print(f"Training for a maximum of {args.trainer.max_epochs} epochs with accelerator {args.trainer.accelerator}...")
    print("--" * 50)
    print("\033[92mUsing NormalizingFlowND model.\033[0m")
    print("--" * 50)
    trainer.fit(LRmodel, datamodule=dm)







if __name__ == "__main__":
    parser = LightningArgumentParser()
    parser.add_lightning_class_args(Trainer, "trainer")
    parser.set_defaults({"trainer.max_epochs": 300, "trainer.num_sanity_val_steps": 2, "trainer.accelerator": "cpu"})

    parser.add_lightning_class_args(NormalizingFlowNDModule, "LRmodel")
    parser.add_lightning_class_args(CustomDataModule, "data")

    if "CREATION_TIMESTAMP" in os.environ:
        timestamp = os.environ["CREATION_TIMESTAMP"]
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parser.add_argument("--run-name", type=str, default=timestamp)
    #parser.add_argument("--ckpt_path", type=str, default="Report/TONF/RUNS/gaussian_3modal_gaussian_3modal_0.001_3blocks_seed3735928558_20260304_135633/epoch=9-val_loss=4.47-standard_data-nobridge.ckpt")

    parser.add_argument("--extra_info", type=str, default="")

    parser.add_argument("--verbose", type=bool, default=False)
    parser.add_argument("--train", type=bool, default=True)
    parser.add_argument("--test",  type=bool, default=False)
    parser.add_argument("--interpolation",  type=bool, default=True)
    parser.add_argument("--full_report", type=bool, help="Run full_report after every epoch.", default=False)
    parser.add_argument("--model_type", type=str, default="NormalizingFlowND", choices=["NormalizingFlowND"], help="Select model type.")
    check_model_parser = parser.parse_args()

    args = parser.parse_args()
    main(args)

