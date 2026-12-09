import os
import random
import sys
from copy import deepcopy

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
import torch

from Z3.models.protein_regressor import CustomLoss, ProteinRegressor
from Z3.test_transfer_ec1_6 import test_model
from Z3.utils.train_utils import freeze_model_layers, set_requires_grad, train_model
from Z3.utils.visualization import plot_model_results
from Z3.utils.result_utils import save_training_results

CONFIG = {
    "z2_checkpoint": "D:/MY_TQM_MODEL/Z2/models/best_model/best_model_train_ec1_prot_t5.pth",
    "merged_file": "D:/MY_TQM_MODEL/data/fireprot/EC1_6_final_merged_balanced_data.csv",
    "train_ratio": 0.8,
    "val_ratio": 0.1,
    "num_splits": 5,
    "output_root": "D:/MY_TQM_MODEL/Z3/nature_ablation_results",
    "batch_size": 128,
    "seed": 42,
}

ATTENTION_PRESETS = {
    "baseline": {"input_attention_type": "none", "hidden_attention_type": "none", "residual_attention_type": "none", "stage_label": "No attention"},
    "progressive_triple_attention": {"input_attention_type": "se", "hidden_attention_type": "gate", "residual_attention_type": "differential", "stage_label": "Z1-SE / Z2-Gate / Z3-Differential"},
    "lightweight_dual_attention": {"input_attention_type": "se", "hidden_attention_type": "gate", "residual_attention_type": "none", "stage_label": "Z1-SE / Z2-Gate / Z3-None"},
    "late_focus_attention": {"input_attention_type": "none", "hidden_attention_type": "none", "residual_attention_type": "differential", "stage_label": "Only Z3 differential attention"},
}

BASE_STRATEGIES = [
    {
        "name": "transfer_freeze_layer1",
        "description": "Load Z2 weights and freeze layer1",
        "load_z2": True,
        "freeze_layer1": True,
        "learning_rate": 5e-4,
        "weight_decay": 1e-5,
        "num_epochs": 80,
        "patience": 10,
    },
    {
        "name": "transfer_full_ft",
        "description": "Load Z2 weights, full fine-tune without freezing any layers (M2→M3 full FT)",
        "load_z2": True,
        "freeze_layer1": False,
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "num_epochs": 80,
        "patience": 10,
    },
    {
        "name": "transfer_two_stage_unfreeze",
        "description": "Load Z2 weights, freeze layer1 first, then unfreeze all layers",
        "two_stage": True,
        "stage1_lr": 5e-4,
        "stage1_epochs": 20,
        "stage1_patience": 8,
        "stage2_lr": 1e-4,
        "stage2_epochs": 80,
        "stage2_patience": 15,
        "weight_decay": 1e-5,
    },
    {
        "name": "from_scratch",
        "description": "Train on EC1_6 from scratch without loading Z2",
        "load_z2": False,
        "freeze_layer1": False,
        "learning_rate": 5e-4,
        "weight_decay": 1e-5,
        "num_epochs": 120,
        "patience": 15,
    },
]

def build_attention_strategies():
    strategies = []
    for preset_name, preset in ATTENTION_PRESETS.items():
        for base in BASE_STRATEGIES:
            strategy = dict(base)
            strategy.update(preset)
            strategy["attention_preset"] = preset_name
            strategy["name"] = f"{base['name']}__{preset_name}"
            strategy["description"] = f"{base['description']} | {preset['stage_label']}"
            strategies.append(strategy)
    return strategies

STRATEGIES = build_attention_strategies()

def _split_dataframe(df: pd.DataFrame, seed: int, train_ratio: float, val_ratio: float):
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return df.iloc[:n_train].copy(), df.iloc[n_train:n_train + n_val].copy(), df.iloc[n_train + n_val:].copy()

def _make_loaders_from_dfs(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, batch_size: int):
    feature_cols = sorted([c for c in train_df.columns if isinstance(c, str) and c.isdigit()], key=lambda x: int(x))
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader
    from Z3.utils.dataset import ProteinDataset
    X_train, y_train = train_df[feature_cols].values, train_df[["DDG"]].values
    X_val, y_val = val_df[feature_cols].values, val_df[["DDG"]].values
    X_test, y_test = test_df[feature_cols].values, test_df[["DDG"]].values
    feature_scaler = StandardScaler()
    X_train_s = feature_scaler.fit_transform(X_train)
    X_val_s = feature_scaler.transform(X_val)
    X_test_s = feature_scaler.transform(X_test)
    label_scaler = StandardScaler()
    y_train_s = label_scaler.fit_transform(y_train)
    y_val_s = label_scaler.transform(y_val)
    y_test_s = label_scaler.transform(y_test)
    train_loader = DataLoader(ProteinDataset(X_train_s, y_train_s, feature_file=CONFIG["merged_file"]), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(ProteinDataset(X_val_s, y_val_s, feature_file=CONFIG["merged_file"]), batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(ProteinDataset(X_test_s, y_test_s, feature_file=CONFIG["merged_file"]), batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, label_scaler, feature_scaler, len(feature_cols)

def load_z2_weights(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)

def build_optimizer(model, learning_rate, weight_decay):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8)

def build_model(input_dim, strategy):
    return ProteinRegressor(
        input_dim=input_dim,
        dropout_rate=0.15,
        use_batch_norm=True,
        use_residual=True,
        input_attention_type=strategy.get("input_attention_type", "none"),
        hidden_attention_type=strategy.get("hidden_attention_type", "none"),
        residual_attention_type=strategy.get("residual_attention_type", "none"),
    )


def _safe_diff(a, b):
    if np.isnan(a) or np.isnan(b):
        return np.nan
    return float(a - b)


def evaluate_strategy(strategy_dir, model_path, label_scaler, test_loader, test_df, strategy):
    test_dir = os.path.join(strategy_dir, "test_results")
    result = test_model(
        model_path=model_path,
        test_loader=test_loader,
        save_path=test_dir,
        label_scaler=label_scaler,
        verbose=False,
        return_predictions=True,
        model_kwargs={
            "input_attention_type": strategy.get("input_attention_type", "none"),
            "hidden_attention_type": strategy.get("hidden_attention_type", "none"),
            "residual_attention_type": strategy.get("residual_attention_type", "none"),
        },
    )
    metrics_all = result["metrics"]
    true_values = result["predictions"]["true"]
    pred_values = result["predictions"]["pred"]
    mut_types = test_df["mut_type"].astype(str).str.lower().values
    dir_mask = mut_types == "dir"
    rev_mask = mut_types == "rev"

    def _subset_metrics(mask):
        if mask.sum() < 2:
            return {"r2": np.nan, "rmse": np.nan, "mae": np.nan, "pearson": np.nan, "spearman": np.nan}
        from Z3.test_transfer_ec1_6 import _calculate_metrics
        return _calculate_metrics(true_values[mask], pred_values[mask])

    m_dir = _subset_metrics(dir_mask)
    m_rev = _subset_metrics(rev_mask)
    metrics = dict(metrics_all)
    metrics.update({
        "dir_pearson": m_dir["pearson"],
        "dir_spearman": m_dir["spearman"],
        "dir_rmse": m_dir["rmse"],
        "rev_pearson": m_rev["pearson"],
        "rev_spearman": m_rev["spearman"],
        "rev_rmse": m_rev["rmse"],
        "r_dir_rev": _safe_diff(m_dir["pearson"], m_rev["pearson"]),
        "delta_mean": float(np.mean(pred_values - true_values)),
    })
    return metrics

def save_common_artifacts(strategy_dir, label_scaler, feature_scaler, history, strategy_name):
    model_dir = os.path.join(strategy_dir, "model")
    result_dir = os.path.join(strategy_dir, "train_results")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)
    joblib.dump(label_scaler, os.path.join(model_dir, "label_scaler.save"))
    joblib.dump(feature_scaler, os.path.join(model_dir, "feature_scaler.save"))
    plot_model_results(history, save_path=os.path.join(result_dir, f"training_history_{strategy_name}.png"))
    save_training_results(history, result_dir)

def train_one_stage(strategy, train_loader, val_loader, test_loader, label_scaler, feature_scaler, input_dim, device):
    strategy_dir = os.path.join(CONFIG["output_root"], strategy["name"], strategy["split_dir"])
    model_dir = os.path.join(strategy_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    model = build_model(input_dim, strategy)
    if strategy.get("load_z2", False):
        load_z2_weights(model, CONFIG["z2_checkpoint"], device)
    freeze_model_layers(model, freeze_layer1=strategy.get("freeze_layer1", False))
    optimizer = build_optimizer(model, strategy["learning_rate"], strategy["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=strategy["num_epochs"], eta_min=strategy["learning_rate"] / 10)
    model_save_name = f"best_model_{strategy['name']}.pth"
    history, best_metrics = train_model(model=model, train_loader=train_loader, val_loader=val_loader, criterion=CustomLoss(mse_weight=1.0, l1_weight=0.05), optimizer=optimizer, scheduler=scheduler, device=device, num_epochs=strategy["num_epochs"], early_stopping_patience=strategy["patience"], checkpoint_dir=model_dir, model_save_name=model_save_name)
    save_common_artifacts(strategy_dir, label_scaler, feature_scaler, history, strategy["name"])
    model_path = os.path.join(model_dir, model_save_name)
    test_metrics = evaluate_strategy(strategy_dir, model_path, label_scaler, test_loader, strategy["test_df"], strategy)
    return best_metrics, test_metrics

def train_two_stage(strategy, train_loader, val_loader, test_loader, label_scaler, feature_scaler, input_dim, device):
    strategy_dir = os.path.join(CONFIG["output_root"], strategy["name"], strategy["split_dir"])
    model_dir = os.path.join(strategy_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    model = build_model(input_dim, strategy)
    load_z2_weights(model, CONFIG["z2_checkpoint"], device)
    criterion = CustomLoss(mse_weight=1.0, l1_weight=0.05)
    freeze_model_layers(model, freeze_layer1=True)
    optimizer1 = build_optimizer(model, strategy["stage1_lr"], strategy["weight_decay"])
    scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer1, T_max=strategy["stage1_epochs"], eta_min=strategy["stage1_lr"] / 10)
    stage1_name = f"best_model_{strategy['name']}_stage1.pth"
    history1, _ = train_model(model=model, train_loader=train_loader, val_loader=val_loader, criterion=criterion, optimizer=optimizer1, scheduler=scheduler1, device=device, num_epochs=strategy["stage1_epochs"], early_stopping_patience=strategy["stage1_patience"], checkpoint_dir=model_dir, model_save_name=stage1_name)
    checkpoint = torch.load(os.path.join(model_dir, stage1_name), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    set_requires_grad(model, True)
    optimizer2 = build_optimizer(model, strategy["stage2_lr"], strategy["weight_decay"])
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=strategy["stage2_epochs"], eta_min=strategy["stage2_lr"] / 10)
    final_name = f"best_model_{strategy['name']}.pth"
    history2, best_metrics = train_model(model=model, train_loader=train_loader, val_loader=val_loader, criterion=criterion, optimizer=optimizer2, scheduler=scheduler2, device=device, num_epochs=strategy["stage2_epochs"], early_stopping_patience=strategy["stage2_patience"], checkpoint_dir=model_dir, model_save_name=final_name)
    combined_history = deepcopy(history1)
    for key, values in history2.items():
        combined_history[key].extend(values)
    save_common_artifacts(strategy_dir, label_scaler, feature_scaler, combined_history, strategy["name"])
    model_path = os.path.join(model_dir, final_name)
    test_metrics = evaluate_strategy(strategy_dir, model_path, label_scaler, test_loader, strategy["test_df"], strategy)
    return best_metrics, test_metrics

def _mean_metrics(metrics_list):
    keys = metrics_list[0].keys()
    return {
        k: float(np.nanmean([m.get(k, np.nan) for m in metrics_list]))
        for k in keys
    }

def main():
    os.makedirs(CONFIG["output_root"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    merged_df = pd.read_csv(CONFIG["merged_file"], index_col=0)
    rows = []
    for strategy in STRATEGIES:
        split_test_metrics = []
        split_val_metrics = []
        for split_idx in range(CONFIG["num_splits"]):
            train_df, val_df, test_df = _split_dataframe(merged_df, seed=int(CONFIG["seed"] + split_idx), train_ratio=CONFIG["train_ratio"], val_ratio=CONFIG["val_ratio"])
            train_loader, val_loader, test_loader, label_scaler, feature_scaler, input_dim = _make_loaders_from_dfs(train_df=train_df, val_df=val_df, test_df=test_df, batch_size=CONFIG["batch_size"])
            strategy_with_split = dict(strategy)
            strategy_with_split["split_dir"] = f"split_{split_idx + 1}"
            strategy_with_split["test_df"] = test_df
            if strategy.get("two_stage", False):
                best_metrics, test_metrics = train_two_stage(strategy_with_split, train_loader, val_loader, test_loader, label_scaler, feature_scaler, input_dim, device)
            else:
                best_metrics, test_metrics = train_one_stage(strategy_with_split, train_loader, val_loader, test_loader, label_scaler, feature_scaler, input_dim, device)
            split_val_metrics.append(best_metrics)
            split_test_metrics.append(test_metrics)
        test_avg = _mean_metrics(split_test_metrics)
        rows.append({
            "strategy": strategy["name"],
            "attention_preset": strategy["attention_preset"],
            "attention_label": strategy["stage_label"],
            "input_attention_type": strategy["input_attention_type"],
            "hidden_attention_type": strategy["hidden_attention_type"],
            "residual_attention_type": strategy["residual_attention_type"],
            "description": strategy["description"],
            "val_r2": float(np.nanmean([m.get("r2", np.nan) for m in split_val_metrics])),
            "val_rmse_scaled": float(np.nanmean([m.get("rmse", np.nan) for m in split_val_metrics])),
            "val_pearson": float(np.nanmean([m.get("pearson_correlation", np.nan) for m in split_val_metrics])),
            "val_spearman": float(np.nanmean([m.get("spearman_correlation", np.nan) for m in split_val_metrics])),
            "test_r2": test_avg["r2"], "test_rmse": test_avg["rmse"], "test_mae": test_avg["mae"], "test_pearson": test_avg["pearson"], "test_spearman": test_avg["spearman"],
            "dir_pearson": test_avg["dir_pearson"], "dir_spearman": test_avg["dir_spearman"], "dir_rmse": test_avg["dir_rmse"],
            "rev_pearson": test_avg["rev_pearson"], "rev_spearman": test_avg["rev_spearman"], "rev_rmse": test_avg["rev_rmse"],
            "r_dir_rev": test_avg["r_dir_rev"], "delta_mean": test_avg["delta_mean"],
        })
        pd.DataFrame(rows).sort_values("test_r2", ascending=False).to_csv(os.path.join(CONFIG["output_root"], "attention_ablation_summary.csv"), index=False)
    summary_df = pd.DataFrame(rows).sort_values("test_r2", ascending=False)
    summary_df.to_csv(os.path.join(CONFIG["output_root"], "attention_ablation_summary.csv"), index=False)
    with open(os.path.join(CONFIG["output_root"], "attention_ablation_summary.txt"), "w", encoding="utf-8") as f:
        f.write("Z3 EC1_6 attention ablation average results\n")
        f.write(summary_df.to_string(index=False))
        f.write("\n")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
