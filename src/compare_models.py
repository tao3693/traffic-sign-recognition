"""Final comparison of the two models: test results, Belgium results and inference speed.

Reads the saved GTSRB test results and Belgium results of the final CNN and ResNet-32,
then times both models in the same run on the same batch of random images.

Usage:
    python -m src.compare_models
"""
import json
import time

import torch

from src.evaluate import load_checkpoint
from src.utils import get_device

TEST_FILES = [
    "results/tests/cnn_img48_adam_lr0.0001_bs64_flatten_ft_B_finetune_1209-0158.json",
    "results/tests/myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110.json",
]
BELGIUM_FILES = [
    "results/belgium/cnn_img48_adam_lr0.0001_bs64_flatten_ft_B_finetune_1209-0158_belgium.json",
    "results/belgium/myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110_belgium.json",
]
WEIGHT_FILES = ["weights/best_cnn.pt", "weights/best_myresnet.pt"]

BATCH_SIZE = 64      # images in the fake batch
WARMUP_RUNS = 10     # untimed runs first (GPU start-up)
TIMED_RUNS = 100     # runs that are timed


def print_test_results():
    """Print test accuracy, top-3 accuracy, macro-F1 and parameter count of each model."""
    print(f'{"Model":<10}{"Test acc":>10}{"Top-3":>10}{"Macro-F1":>10}{"Params":>12}')
    for path in TEST_FILES:
        with open(path) as f:
            result = json.load(f)
        print(f'{result["model"]:<10}{result["test_acc"]:>10.2%}{result["top3_acc"]:>10.2%}{result["macro_f1"]:>10.4f}{result["params"]:>12,}')


def print_belgium_results():
    """Print the accuracy of each model on the Belgium test images."""
    print(f'{"Model":<10}{"Belgium":>10}')
    for path in BELGIUM_FILES:
        with open(path) as f:
            result = json.load(f)
        print(f'{result["model"]:<10}{result["test_acc"]:>10.2%}')


def print_speed():
    """Time both models in one run: same random batch, warm-up runs, then timed runs."""
    device = get_device()

    print(f'{"Model":<10}{"ms/image":>10}')
    for path in WEIGHT_FILES:
        model, cfg = load_checkpoint(path, device)
        torch.manual_seed(0)                     # same fake batch for both models
        size = cfg["img_size"]
        x = torch.randn(BATCH_SIZE, 3, size, size).to(device)
        with torch.no_grad():
            for _ in range(WARMUP_RUNS):         # warm-up, not timed
                model(x)
            # wait for the GPU to finish before reading the clock
            # https://pytorch.org/docs/stable/generated/torch.cuda.synchronize.html
            if device.type == "cuda":
                torch.cuda.synchronize()
            # https://docs.python.org/3/library/time.html#time.perf_counter
            start = time.perf_counter()
            for _ in range(TIMED_RUNS):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()
        total = end - start                      # seconds for TIMED_RUNS x BATCH_SIZE images
        ms_per_image = total / (TIMED_RUNS * BATCH_SIZE) * 1000
        print(f'{cfg["model"]:<10}{ms_per_image:>10.3f}')


def main():
    print_test_results()
    print_belgium_results()
    print_speed()


if __name__ == "__main__":
    main()
