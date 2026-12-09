import argparse
import os
import sys
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm import tqdm

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from Z3.models.protein_regressor import ProteinRegressor
from Z3.utils.data_load_ec1_6 import load_test_data_ec1_6

plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.style.use("seaborn-v0_8-whitegrid")
warnings.filterwarnings("ignore")

DEFAULT_SPLIT_ROOT = "D:/MY_TQM_MODEL/data/fireprot/EC1_6_splits_grouped"
DEFAULT_MODEL_ROOT = "D:/MY_TQM_MODEL/Z3/models"
DEFAULT_RESULT_ROOT = "D:/MY_TQM_MODEL/Z3/results"

def _calculate_metrics(true_values, pred_values):
    return {
        "r2": r2_score(true_values, pred_values),
        "rmse": np.sqrt(mean_squared_error(true_values, pred_values)),
        "mae": mean_absolute_error(true_values, pred_values),
        "pearson": np.corrcoef(true_values, pred_values)[0, 1],
        "spearman": spearmanr(true_values, pred_values)[0],
        "n_samples": len(true_values),
    }

def _create_visualization(true_values, pred_values, metrics, save_path, result_prefix):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    ax1.set_facecolor("#fafafa")
    ax1.scatter(true_values, pred_values, c=pred_values, cmap="viridis",
                alpha=0.6, s=20, edgecolors="none")
    min_val = min(min(true_values), min(pred_values))
    max_val = max(max(true_values), max(pred_values))
    ax1.plot([min_val, max_val], [min_val, max_val], "r--", alpha=0.8, linewidth=2)
    z = np.polyfit(true_values, pred_values, 1)
    ax1.plot(true_values, np.poly1d(z)(true_values), "orange", linewidth=2, alpha=0.8)
    ax1.set_xlabel("True ΔΔG (kcal/mol)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Predicted ΔΔG (kcal/mol)", fontsize=12, fontweight="bold")
    ax1.set_title("Protein Stability Prediction", fontsize=14, fontweight="bold", pad=20)
    metrics_text = (
        f"R² = {metrics['r2']:.3f}\n"
        f"RMSE = {metrics['rmse']:.3f}\n"
        f"PCC = {metrics['pearson']:.3f}\n"
        f"SCC = {metrics['spearman']:.3f}"
    )
    ax1.text(0.05, 0.95, metrics_text, transform=ax1.transAxes, verticalalignment="top",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="gray", alpha=0.9),
             fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
    ax1.set_aspect("equal", adjustable="box")

    residuals = pred_values - true_values
    ax2.scatter(pred_values, residuals, alpha=0.6, s=20, c="steelblue", edgecolors="none")
    ax2.axhline(y=0, color="red", linestyle="--", alpha=0.8, linewidth=2)
    ax2.set_xlabel("Predicted ΔΔG (kcal/mol)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Residuals (kcal/mol)", fontsize=12, fontweight="bold")
    ax2.set_title("Residual Analysis", fontsize=14, fontweight="bold", pad=20)
    ax2.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
    ax2.set_facecolor("#fafafa")
    ax2.text(0.05, 0.95, f"Residual σ = {np.std(residuals):.3f}",
             transform=ax2.transAxes, verticalalignment="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9),
             fontsize=11, fontweight="bold")

    plt.tight_layout()
    plot_path = os.path.join(save_path, f"{result_prefix}_analysis.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close()
    return plot_path

def _save_results(true_values, pred_values, metrics, save_path, result_prefix):
    results_df = pd.DataFrame({
        "True_Values": true_values,
        "Predicted_Values": pred_values,
        "Residuals": pred_values - true_values,
        "Absolute_Error": np.abs(pred_values - true_values),
    })
    csv_path = os.path.join(save_path, f"{result_prefix}_predictions.csv")
    results_df.to_csv(csv_path, index=False)

    metrics_path = os.path.join(save_path, f"{result_prefix}_metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("=== Protein Stability Prediction Evaluation Report ===\n\n")
        f.write("Performance Metrics:\n")
        f.write(f"   R² Score:            {metrics['r2']:.4f}\n")
        f.write(f"   RMSE:                {metrics['rmse']:.4f}\n")
        f.write(f"   MAE:                 {metrics['mae']:.4f}\n")
        f.write(f"   Pearson Correlation: {metrics['pearson']:.4f}\n")
        f.write(f"   Spearman Correlation:{metrics['spearman']:.4f}\n\n")
        f.write("Data Statistics:\n")
        f.write(f"   Number of samples:   {len(true_values)}\n")
        f.write(f"   True value range:    [{true_values.min():.3f}, {true_values.max():.3f}]\n")
        f.write(f"   Predicted range:     [{pred_values.min():.3f}, {pred_values.max():.3f}]\n")
        f.write(f"   Residual standard deviation: {np.std(pred_values - true_values):.4f}\n")
    return csv_path, metrics_path

def test_model(model_path, test_loader, save_path, label_scaler=None,
               verbose=True, return_predictions=False, model_kwargs=None):
    os.makedirs(save_path, exist_ok=True)
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    dataset_name = os.path.splitext(os.path.basename(test_loader.dataset.feature_file))[0]
    result_prefix = f"{model_name}_{dataset_name}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_kwargs = model_kwargs or {}
    model = ProteinRegressor(
        input_dim=test_loader.dataset.features.shape[1],
        dropout_rate=0.0, use_batch_norm=True, use_residual=True, **model_kwargs,
    )
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    true_values, pred_values = [], []
    pbar = tqdm(test_loader, desc="Inference", unit="batch") if verbose else test_loader
    with torch.no_grad():
        for inputs, targets in pbar:
            inputs = inputs.to(device)
            outputs = model(inputs)
            true_values.extend(targets.numpy().reshape(-1))
            pred_values.extend(outputs.cpu().numpy().reshape(-1))

    true_values = np.array(true_values)
    pred_values = np.array(pred_values)
    if label_scaler is not None:
        true_values = label_scaler.inverse_transform(true_values.reshape(-1, 1)).flatten()
        pred_values = label_scaler.inverse_transform(pred_values.reshape(-1, 1)).flatten()

    metrics = _calculate_metrics(true_values, pred_values)
    plot_path = _create_visualization(true_values, pred_values, metrics, save_path, result_prefix)
    csv_path, metrics_path = _save_results(true_values, pred_values, metrics, save_path, result_prefix)

    if verbose:
        print("\nTest Results:")
        print(f"   R² Score: {metrics['r2']:.4f}")
        print(f"   RMSE:     {metrics['rmse']:.4f}")
        print(f"   Pearson:  {metrics['pearson']:.4f}")
        print(f"   Spearman: {metrics['spearman']:.4f}")
        print(f"   Number of samples: {metrics['n_samples']}")

    out = {"metrics": metrics,
           "files": {"plot": plot_path, "data": csv_path, "metrics": metrics_path}}
    if return_predictions:
        out["predictions"] = {"true": true_values, "pred": pred_values}
    return out

def test_seed(seed, split_root=DEFAULT_SPLIT_ROOT, model_root=DEFAULT_MODEL_ROOT,
              result_root=DEFAULT_RESULT_ROOT, batch_size=512, verbose=True,
              input_attention_type="none", hidden_attention_type="none",
              residual_attention_type="none"):
    split_dir = os.path.join(split_root, f"seed_{seed}")
    model_dir = os.path.join(model_root, f"seed_{seed}")
    test_file = os.path.join(split_dir, "test_ec1_6_prot_t5.csv")
    model_path = os.path.join(model_dir, "best_model_train_ec1_6_prot_t5.pth")
    scaler_path = os.path.join(model_dir, "label_scaler.save")
    feature_scaler_path = os.path.join(model_dir, "feature_scaler.save")
    save_path = os.path.join(result_root, f"seed_{seed}")
    for f in (test_file, model_path, scaler_path, feature_scaler_path):
        if not os.path.exists(f):
            raise FileNotFoundError(f"Missing file. Complete split and training for this seed first: {f}")

    label_scaler = joblib.load(scaler_path)
    feature_scaler = joblib.load(feature_scaler_path)
    test_loader, _ = load_test_data_ec1_6(
        test_file=test_file, batch_size=batch_size,
        label_scaler=label_scaler, feature_scaler=feature_scaler, label_col="DDG",
    )
    model_kwargs = {
        "input_attention_type": input_attention_type,
        "hidden_attention_type": hidden_attention_type,
        "residual_attention_type": residual_attention_type,
    }
    return test_model(model_path=model_path, test_loader=test_loader,
                      label_scaler=label_scaler, save_path=save_path,
                      verbose=verbose, return_predictions=True, model_kwargs=model_kwargs)

def parse_args():
    ap = argparse.ArgumentParser(description="EC1_6 test for a single seed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-root", default=DEFAULT_SPLIT_ROOT)
    ap.add_argument("--model-root", default=DEFAULT_MODEL_ROOT)
    ap.add_argument("--result-root", default=DEFAULT_RESULT_ROOT)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--input-attention-type", default="none")
    ap.add_argument("--hidden-attention-type", default="none")
    ap.add_argument("--residual-attention-type", default="none")
    return ap.parse_args()

if __name__ == "__main__":
    a = parse_args()
    test_seed(seed=a.seed, split_root=a.split_root, model_root=a.model_root,
              result_root=a.result_root, batch_size=a.batch_size,
              input_attention_type=a.input_attention_type,
              hidden_attention_type=a.hidden_attention_type,
              residual_attention_type=a.residual_attention_type)