import os
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
import joblib

from models.protein_regressor import ProteinRegressor, CustomLoss  # pyright: ignore[reportMissingImports]
from utils.model_utils import train_model, evaluate_model, evaluate_metrics
from utils.data_load import load_and_preprocess_data
from utils.visualization import plot_model_results
from utils.result_utils import save_training_results



def train_protein_stability_model(
        train_file="D:/MY_TQM_MODEL/data/fireprot/EC1_group_splits/train_ec1_prot_t5.csv",
        val_file="D:/MY_TQM_MODEL/data/fireprot/EC1_group_splits/val_ec1_prot_t5.csv",
        model_dir="D:/MY_TQM_MODEL/Z1/models/EC1/best_model",
        save_path="D:/MY_TQM_MODEL/Z1/results/EC1/",
        batch_size=512,
        learning_rate=0.0005,
        weight_decay=1e-5,
        num_epochs=80,
        early_stopping_patience=10,
        input_attention_type="none",
        hidden_attention_type="none",
        residual_attention_type="none",
):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)

    feature_name = os.path.basename(train_file)
    feature_name = os.path.splitext(feature_name)[0]
    
    model_save_path = os.path.join(model_dir, f'best_model_{feature_name}.pth')
    
    train_loader, val_loader, label_scaler, feature_scaler, input_dim = load_and_preprocess_data(
        train_file=train_file,
        val_file=val_file,
        batch_size=batch_size
    )
    # 保存 scaler
    joblib.dump(label_scaler, os.path.join(model_dir, 'label_scaler.save'))
    joblib.dump(feature_scaler, os.path.join(model_dir, 'feature_scaler.save'))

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

    criterion = CustomLoss(mse_weight=1.0, l1_weight=0.05)

    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=learning_rate, 
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=num_epochs,
        eta_min=learning_rate/10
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
        model_save_name=f'best_model_{feature_name}.pth'
    )

    history_plot_path = os.path.join(save_path, f'training_history_{feature_name}.png')
    plot_model_results(history, save_path=history_plot_path)

    results_save_path = os.path.join(save_path, f'results_{feature_name}')
    os.makedirs(results_save_path, exist_ok=True)
    final_results = save_training_results(history, results_save_path)

    return history, best_metrics


if __name__ == "__main__":
    train_protein_stability_model()