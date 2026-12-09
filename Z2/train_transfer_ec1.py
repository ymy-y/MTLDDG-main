import os
import sys

# Enable importing Z2 packages when running this script directly
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
import joblib

from Z2.models.protein_regressor import ProteinRegressor, CustomLoss
from Z2.utils.data_load_ec1 import load_and_preprocess_data_ec1
from Z2.utils.train_utils import train_model, freeze_model_layers
from Z2.utils.visualization import plot_model_results
from Z2.utils.result_utils import save_training_results

def train_transfer_ec1(
    z1_checkpoint="D:/MY_TQM_MODEL/Z1/models/mega/best_model/best_model_train_prot_t5.pth",
    train_file="D:/MY_TQM_MODEL/data/fireprot/EC1_group_splits/train_ec1_prot_t5.csv",
    val_file="D:/MY_TQM_MODEL/data/fireprot/EC1_group_splits/val_ec1_prot_t5.csv",
    model_dir="D:/MY_TQM_MODEL/Z2/models/best_model",
    save_path="D:/MY_TQM_MODEL/Z2/results/",
    batch_size=512,
    learning_rate=5e-4,
    weight_decay=1e-5,
    num_epochs=80,
    early_stopping_patience=10,
    freeze_layer1=True,
    input_attention_type="none",
    hidden_attention_type="none",
    residual_attention_type="none",
):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)

    feature_name = os.path.splitext(os.path.basename(train_file))[0]
    model_save_name = f"best_model_{feature_name}.pth"

    train_loader, val_loader, label_scaler, feature_scaler, input_dim = (
        load_and_preprocess_data_ec1(
            train_file=train_file, val_file=val_file, batch_size=batch_size, label_col="DDG"
        )
    )

    # Save scalers to the Z2 model directory
    joblib.dump(label_scaler, os.path.join(model_dir, "label_scaler.save"))
    joblib.dump(feature_scaler, os.path.join(model_dir, "feature_scaler.save"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\ndevice: {device}")

    model = ProteinRegressor(
        input_dim=input_dim,
        dropout_rate=0.15,
        use_batch_norm=True,
        use_residual=True,
        input_attention_type=input_attention_type,
        hidden_attention_type=hidden_attention_type,
        residual_attention_type=residual_attention_type,
    )

    # Load Z1 checkpoint (supports both dict wrapper and raw state dict)
    checkpoint = torch.load(z1_checkpoint, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        print(f"Z1 weights loaded (epoch={checkpoint.get('epoch', 'N/A')})")
    else:
        model.load_state_dict(checkpoint, strict=True)
        print("Z1 weights loaded")

    # Freeze selected layers for transfer learning
    freeze_model_layers(model, freeze_layer1=freeze_layer1)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Freeze strategy: freeze_layer1={freeze_layer1} | trainable {trainable}/{total}")

    criterion = CustomLoss(mse_weight=1.0, l1_weight=0.05)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=learning_rate / 10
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

    return history, best_metrics

if __name__ == "__main__":
    train_transfer_ec1()