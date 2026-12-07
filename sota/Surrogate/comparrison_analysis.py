"""Prediction-table and calibration plots for surrogate analysis."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import glob
import argparse
import os
import json

def get_label_from_info(info):
    if info["use bays"] is False:
        return "baseline"
    else:
        local_inference = info["baysian_kwargs"]["local_inference"]
        return f"BRAIN (k={local_inference})"

def main(glob_str, output_dir):
    """
    compares the results from json files produced by eval.py for all tests represented by glob_str
    makes the same analysis plots as eval.py with one line per trial, and saved the figure to output_dir
    """
    output_file = os.path.join(output_dir, "comparison.png")
    os.makedirs(output_dir, exist_ok=True)
    json_files = glob.glob(glob_str, recursive=True)
    print(f"Found {len(json_files)} json files")

    all_info = {}
    for json_file in json_files:
        with open(json_file) as _f:
            info = json.load(_f)
        label = get_label_from_info(info)
        all_info[label] = info

    # plot results from all trials
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10))

    labels = sorted([l for l in all_info])

    for label, info in all_info.items():
        train_sizes = info["train_sizes"]
        metrics_tau_top_10p = info["metrics_tau_top_10p"]
        metrics_tau = info["kendall_tau"]
        metrics_mse = info["mse"]
        linestyle = "-" if label == "baseline" or "k=-1" in label else "--"
        ax1.plot(train_sizes, metrics_tau_top_10p, marker='o', linestyle=linestyle, label=label)
        ax1.set_title(f'Surrogate Kendall Tau on Test Set')
        ax1.set_xlabel('Train Samples')
        ax1.set_ylabel('Kendall Tau Top 10%')
        ax1.grid(True)
        ax1.legend()

        ax2.plot(train_sizes, metrics_tau, marker='o', linestyle=linestyle, label=label)
        ax2.set_title(f'Surrogate Kendall Tau on Test Set')
        ax2.set_xlabel('Train Samples')
        ax2.set_ylabel('Kendall Tau')
        ax2.grid(True)
        ax2.legend()
        
        ax3.plot(train_sizes, metrics_mse, marker='s', linestyle=linestyle, label=label)
        ax3.set_title(f'Surrogate MSE on Test Set')
        ax3.set_xlabel('Train Samples')
        ax3.set_ylabel('MSE')
        ax3.set_yscale("log")
        ax3.grid(True)
        ax3.legend()
    plt.suptitle(f"Effects of hyperparameter K on BRAIN")
    plt.tight_layout()
    plt.savefig(output_file)
    print(f"Surrogate comparison plot saved to {output_file}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('glob_str', type=str, help='glob string for all jsons to compare')
    parser.add_argument('output_dir', type=str, help='folder to save plot to')
    args = parser.parse_args()
    main(args.glob_str, args.output_dir)