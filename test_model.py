import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr
import joblib
from tqdm import tqdm
import warnings

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid')
warnings.filterwarnings('ignore')

from models.protein_regressor import ProteinRegressor
from utils.data_load import load_and_preprocess_data, load_test_data

def test_model(
    model_path,
    test_loader,
    save_path='results',
    label_scaler=None,
    verbose=True
):
    os.makedirs(save_path, exist_ok=True)

    model_name = os.path.splitext(os.path.basename(model_path))[0]
    dataset_name = os.path.splitext(os.path.basename(test_loader.dataset.feature_file))[0]
    result_prefix = f"{model_name}_{dataset_name}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if verbose:
        print("Starting model test...")
        print(f"Using device: {device}")

    model = ProteinRegressor(
        input_dim=test_loader.dataset.features.shape[1],
        dropout_rate=0.0,
        use_batch_norm=True,
        use_residual=True,
    )

    try:
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            if verbose:
                print(f"Model loaded (Epoch: {checkpoint.get('epoch', 'N/A')})")
        else:
            model.load_state_dict(checkpoint)
            if verbose:
                print("Model weights loaded")
    except Exception as e:
        print(f"Failed to load model: {str(e)}")
        raise

    model.to(device)
    model.eval()

    true_values = []
    pred_values = []

    if verbose:
        print("Running inference...")
        pbar = tqdm(test_loader, desc="Inference", unit="batch")
    else:
        pbar = test_loader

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

    plot_path = _create_visualization(
        true_values, pred_values, metrics,
        save_path, result_prefix
    )

    csv_path, metrics_path = _save_results(
        true_values, pred_values, metrics,
        save_path, result_prefix
    )

    if verbose:
        print("\nTest Results:")
        print(f"   R² Score:     {metrics['r2']:.4f}")
        print(f"   RMSE:         {metrics['rmse']:.4f}")
        print(f"   Pearson:      {metrics['pearson']:.4f}")
        print(f"   Spearman:     {metrics['spearman']:.4f}")
        print(f"\nOutput files:")
        print(f"   Plot: {os.path.basename(plot_path)}")
        print(f"   Data: {os.path.basename(csv_path)}")
        print(f"   Metrics: {os.path.basename(metrics_path)}")

    return {
        'r2': metrics['r2'],
        'rmse': metrics['rmse'],
        'pearson_correlation': metrics['pearson'],
        'spearman_correlation': metrics['spearman'],
        'mae': metrics['mae'],
        'files': {
            'plot': plot_path,
            'data': csv_path,
            'metrics': metrics_path
        }
    }

def _calculate_metrics(true_values, pred_values):
    return {
        'r2': r2_score(true_values, pred_values),
        'rmse': np.sqrt(mean_squared_error(true_values, pred_values)),
        'mae': mean_absolute_error(true_values, pred_values),
        'pearson': np.corrcoef(true_values, pred_values)[0, 1],
        'spearman': spearmanr(true_values, pred_values)[0]
    }

def _create_visualization(true_values, pred_values, metrics, save_path, result_prefix):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    ax1.set_facecolor('#fafafa')
    scatter = ax1.scatter(true_values, pred_values,
                          c=pred_values, cmap='viridis',
                          alpha=0.6, s=20, edgecolors='none')

    min_val = min(min(true_values), min(pred_values))
    max_val = max(max(true_values), max(pred_values))
    ax1.plot([min_val, max_val], [min_val, max_val],
             'r--', alpha=0.8, linewidth=2, label='Perfect Prediction')

    z = np.polyfit(true_values, pred_values, 1)
    p = np.poly1d(z)
    ax1.plot(true_values, p(true_values),
             'orange', linewidth=2, alpha=0.8, label='Regression Line')

    ax1.set_xlabel('True ΔΔG (kcal/mol)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Predicted ΔΔG (kcal/mol)', fontsize=12, fontweight='bold')
    ax1.set_title('Protein Stability Prediction', fontsize=14, fontweight='bold', pad=20)

    metrics_text = (f"R² = {metrics['r2']:.3f}\n"
                    f"RMSE = {metrics['rmse']:.3f}\n"
                    f"PCC = {metrics['pearson']:.3f}\n"
                    f"SCC = {metrics['spearman']:.3f}")

    ax1.text(0.05, 0.95, metrics_text,
             transform=ax1.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                       edgecolor='gray', alpha=0.9),
             fontsize=11, fontweight='bold')

    ax1.legend(loc='lower right', frameon=True, fancybox=True, shadow=True)
    ax1.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax1.set_aspect('equal', adjustable='box')

    residuals = pred_values - true_values
    ax2.scatter(pred_values, residuals, alpha=0.6, s=20,
                c='steelblue', edgecolors='none')
    ax2.axhline(y=0, color='red', linestyle='--', alpha=0.8, linewidth=2)
    ax2.set_xlabel('Predicted ΔΔG (kcal/mol)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Residuals (kcal/mol)', fontsize=12, fontweight='bold')
    ax2.set_title('Residual Analysis', fontsize=14, fontweight='bold', pad=20)
    ax2.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax2.set_facecolor('#fafafa')

    residual_std = np.std(residuals)
    ax2.text(0.05, 0.95, f'Residual σ = {residual_std:.3f}',
             transform=ax2.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                       edgecolor='gray', alpha=0.9),
             fontsize=11, fontweight='bold')

    plt.tight_layout()

    plot_path = os.path.join(save_path, f'{result_prefix}_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    return plot_path

def _save_results(true_values, pred_values, metrics, save_path, result_prefix):
    results_df = pd.DataFrame({
        'True_Values': true_values,
        'Predicted_Values': pred_values,
        'Residuals': pred_values - true_values,
        'Absolute_Error': np.abs(pred_values - true_values)
    })
    csv_path = os.path.join(save_path, f'{result_prefix}_predictions.csv')
    results_df.to_csv(csv_path, index=False)

    metrics_path = os.path.join(save_path, f'{result_prefix}_metrics.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write("=== Protein Stability Prediction Evaluation Report ===\n\n")
        f.write("Performance Metrics:\n")
        f.write(f"   R² Score:           {metrics['r2']:.4f}\n")
        f.write(f"   RMSE:               {metrics['rmse']:.4f}\n")
        f.write(f"   MAE:                {metrics['mae']:.4f}\n")
        f.write(f"   Pearson Correlation: {metrics['pearson']:.4f}\n")
        f.write(f"   Spearman Correlation: {metrics['spearman']:.4f}\n\n")

        f.write("Data Statistics:\n")
        f.write(f"   Number of samples:  {len(true_values)}\n")
        f.write(f"   True value range:   [{true_values.min():.3f}, {true_values.max():.3f}]\n")
        f.write(f"   Predicted range:    [{pred_values.min():.3f}, {pred_values.max():.3f}]\n")
        f.write(f"   Residual std:       {np.std(pred_values - true_values):.4f}\n")

    return csv_path, metrics_path

def main():
    MODEL_PATH = "D:/MY_TQM_MODEL/Z1/models/EC1/best_model/best_model_train_ec1_prot_t5.pth"
    SCALER_PATH = "D:/MY_TQM_MODEL/Z1/models/EC1/best_model/label_scaler.save"
    FEATURE_SCALER_PATH = "D:/MY_TQM_MODEL/Z1/models/EC1/best_model/feature_scaler.save"
    TEST_FILE = "D:/MY_TQM_MODEL/data/fireprot/EC1_group_splits/test_ec1_prot_t5.csv"
    SAVE_PATH = "D:/MY_TQM_MODEL/Z1/results/EC1/"

    print("Protein Stability Prediction Test")
    print("=" * 50)

    try:
        if os.path.exists(SCALER_PATH) and os.path.exists(FEATURE_SCALER_PATH):
            label_scaler = joblib.load(SCALER_PATH)
            feature_scaler = joblib.load(FEATURE_SCALER_PATH)
            print("Label and feature scalers loaded")
        else:
            missing_files = []
            if not os.path.exists(SCALER_PATH):
                missing_files.append(SCALER_PATH)
            if not os.path.exists(FEATURE_SCALER_PATH):
                missing_files.append(FEATURE_SCALER_PATH)
            raise FileNotFoundError(f"Scaler files not found: {', '.join(missing_files)}")

        print("Loading test data...")
        test_loader, input_dim = load_test_data(
            test_file=TEST_FILE,
            batch_size=512,
            label_scaler=label_scaler,
            feature_scaler=feature_scaler
        )
        print(f"Test data loaded (samples: {len(test_loader.dataset)})")

        results = test_model(
            model_path=MODEL_PATH,
            test_loader=test_loader,
            label_scaler=label_scaler,
            save_path=SAVE_PATH,
            verbose=True
        )

        print("\nTest completed")

    except FileNotFoundError as e:
        print(f"File not found: {e}")
    except Exception as e:
        print(f"Error during testing: {e}")
        raise

if __name__ == "__main__":
    main()