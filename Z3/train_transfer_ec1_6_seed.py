import argparse
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import joblib
import torch

from Z3.models.protein_regressor import ProteinRegressor, CustomLoss
from Z3.utils.data_load_ec1_6 import load_and_preprocess_data_ec1_6
from Z3.utils.train_utils import train_model, freeze_model_layers
from Z3.utils.visualization import plot_model_results
from Z3.utils.result_utils import save_training_results

DEFAULT_SPLIT_ROOT = "D:/MY_TQM_MODEL/data/fireprot/EC1_6_splits_grouped"
DEFAULT_MODEL_ROOT = "D:/MY_TQM_MODEL/Z3/models"
DEFAULT_RESULT_ROOT = "D:/MY_TQM_MODEL/Z3/results"

def paths_for_seed(seed, split_root, model_root, result_root):
    split_dir = os.path.join(split_root, f"seed_{seed}")
    model_dir = os.path.join(model_root, f"seed_{seed}")
    save_path = os.path.join(result_root, f"seed_{seed}")
    return {
        "train_file": os.path.join(split_dir, "train_ec1_6_prot_t5.csv"),
        "val_file": os.path.join(split_dir, "val_ec1_6_prot_t5.csv"),
        "test_file": os.path.join(split_dir, "test_ec1_6_prot_t5.csv"),
        "model_dir": model_dir,
        "save_path": save_path,
    }

def train_transfer_ec1_6_seed(
    seed,
    z2_checkpoint="D:/MY_TQM_MODEL/Z2/models/best_model/best_model_train_ec1_prot_t5.pth",
    split_root=DEFAULT_SPLIT_ROOT,
    model_root=DEFAULT_MODEL_ROOT,
    result_root=DEFAULT_RESULT_ROOT,
    batch_size=128,
    learning_rate=5e-4,
    weight_decay=1e-5,
    num_epochs=80,
    early_stopping_patience=10,
    freeze_layer1=True,
    input_attention_type="none",
    hidden_attention_type="none",
    residual_attention_type="none",
):
    p = paths_for_seed(seed, split_root, model_root, result_root)
    train_file, val_file = p["train_file"], p["val_file"]
    model_dir, save_path = p["model_dir"], p["save_path"]
    for f in (train_file, val_file):
        if not os.path.exists(f):
            raise FileNotFoundError(f"Missing split file. Run split_ec1_6_grouped.py first: {f}")

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)

    feature_name = os.path.splitext(os.path.basename(train_file))[0]
    model_save_name = f"best_model_{feature_name}.pth"

    train_loader, val_loader, label_scaler, feature_scaler, input_dim = (
        load_and_preprocess_data_ec1_6(
            train_file=train_file, val_file=val_file,
            batch_size=batch_size, label_col="DDG",
        )
    )

    joblib.dump(label_scaler, os.path.join(model_dir, "label_scaler.save"))
    joblib.dump(feature_scaler, os.path.join(model_dir, "feature_scaler.save"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[seed {seed}] device: {device}")
    print(f"[seed {seed}] train = {len(train_loader.dataset)}, val = {len(val_loader.dataset)}")

    model = ProteinRegressor(
        input_dim=input_dim, dropout_rate=0.15, use_batch_norm=True, use_residual=True,
        input_attention_type=input_attention_type,
        hidden_attention_type=hidden_attention_type,
        residual_attention_type=residual_attention_type,
    )

    checkpoint = torch.load(z2_checkpoint, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        print(f"[seed {seed}] Z2 weights loaded (epoch={checkpoint.get('epoch', 'N/A')})")
    else:
        model.load_state_dict(checkpoint, strict=True)
        print(f"[seed {seed}] Z2 weights loaded")

    freeze_model_layers(model, freeze_layer1=freeze_layer1)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[seed {seed}] freeze strategy: freeze_layer1={freeze_layer1} | trainable {trainable}/{total}")

    criterion = CustomLoss(mse_weight=1.0, l1_weight=0.05)
    optimizer = torch.optim.AdamW(
        [p_ for p_ in model.parameters() if p_.requires_grad],
        lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=learning_rate / 10,
    )

    history, best_metrics = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=num_epochs,
        early_stopping_patience=early_stopping_patience,
        checkpoint_dir=model_dir,
        model_save_name=model_save_name,
    )

    history_plot_path = os.path.join(save_path, f"training_history_{feature_name}.png")
    plot_model_results(history, save_path=history_plot_path)

    results_save_path = os.path.join(save_path, f"results_{feature_name}")
    os.makedirs(results_save_path, exist_ok=True)
    save_training_results(history, results_save_path)

    print(f"[seed {seed}] best model saved: {os.path.join(model_dir, model_save_name)}")
    return history, best_metrics

def parse_args():
    ap = argparse.ArgumentParser(description="EC1_6 transfer training for a single seed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--z2-checkpoint",
                    default="D:/MY_TQM_MODEL/Z2/models/best_model/best_model_train_ec1_prot_t5.pth")
    ap.add_argument("--split-root", default=DEFAULT_SPLIT_ROOT)
    ap.add_argument("--model-root", default=DEFAULT_MODEL_ROOT)
    ap.add_argument("--result-root", default=DEFAULT_RESULT_ROOT)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--learning-rate", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--num-epochs", type=int, default=80)
    ap.add_argument("--early-stopping-patience", type=int, default=10)
    ap.add_argument("--no-freeze-layer1", action="store_true")
    ap.add_argument("--input-attention-type", default="none")
    ap.add_argument("--hidden-attention-type", default="none")
    ap.add_argument("--residual-attention-type", default="none")
    return ap.parse_args()

if __name__ == "__main__":
    a = parse_args()
    train_transfer_ec1_6_seed(
        seed=a.seed,
        z2_checkpoint=a.z2_checkpoint,
        split_root=a.split_root,
        model_root=a.model_root,
        result_root=a.result_root,
        batch_size=a.batch_size,
        learning_rate=a.learning_rate,
        weight_decay=a.weight_decay,
        num_epochs=a.num_epochs,
        early_stopping_patience=a.early_stopping_patience,
        freeze_layer1=not a.no_freeze_layer1,
        input_attention_type=a.input_attention_type,
        hidden_attention_type=a.hidden_attention_type,
        residual_attention_type=a.residual_attention_type,
    )