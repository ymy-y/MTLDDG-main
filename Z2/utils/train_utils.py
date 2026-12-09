import os
from tqdm import tqdm
import numpy as np
import torch
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import spearmanr

def set_requires_grad(module, requires_grad: bool):
    for p in module.parameters():
        p.requires_grad = requires_grad

def freeze_model_layers(model, freeze_layer1=True):
    """
    Freezing strategy (extendable):
    - If freeze_layer1=True, freeze layer1 (1024->512) and its batch normalization parameters
    - layer2, res_proj, output_layer remain trainable
    """
    if freeze_layer1 and hasattr(model, "layer1"):
        set_requires_grad(model.layer1, False)
    return model

def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    num_epochs=80,
    early_stopping_patience=10,
    checkpoint_dir=None,
    model_save_name=None,
):
    model.to(device)
    best_val_loss = float("inf")
    patience_counter = 0
    best_metrics = None
    best_epoch = 0
    history = {
        "train_loss": [],
        "val_loss": [],
        "r2": [],
        "rmse": [],
        "pearson_correlation": [],
        "spearman_correlation": [],
    }

    progress_bar = tqdm(total=num_epochs, desc="Training")

    try:
        for epoch in range(num_epochs):
            model.train()
            train_loss = 0.0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            train_loss /= len(train_loader)

            model.eval()
            val_loss = 0.0
            all_preds = []
            all_targets = []
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()
                    all_preds.extend(outputs.cpu().numpy())
                    all_targets.extend(targets.cpu().numpy())

            val_loss /= len(val_loader)
            all_preds = np.array(all_preds)
            all_targets = np.array(all_targets)

            r2 = r2_score(all_targets, all_preds)
            rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
            pearson_corr = np.corrcoef(all_targets.ravel(), all_preds.ravel())[0, 1]
            spearman_corr = spearmanr(all_targets, all_preds)[0]

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["r2"].append(r2)
            history["rmse"].append(rmse)
            history["pearson_correlation"].append(pearson_corr)
            history["spearman_correlation"].append(spearman_corr)

            progress_bar.set_description(
                f"Loss: {train_loss:.4f} Val: {val_loss:.4f} R²: {r2:.4f}"
            )
            progress_bar.update(1)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_metrics = {
                    "r2": r2,
                    "rmse": rmse,
                    "pearson_correlation": pearson_corr,
                    "spearman_correlation": spearman_corr,
                }
                best_epoch = epoch + 1
                patience_counter = 0

                if checkpoint_dir and model_save_name:
                    os.makedirs(checkpoint_dir, exist_ok=True)
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "val_loss": val_loss,
                            "r2": r2,
                            "rmse": rmse,
                        },
                        os.path.join(checkpoint_dir, model_save_name),
                    )
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    break

            if isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
                scheduler.step()
            else:
                scheduler.step(val_loss)
    finally:
        progress_bar.close()
        print(f"\nTraining stopped at epoch {epoch + 1}")
        print(f"Best model obtained at epoch {best_epoch}")
        if best_metrics:
            print(f"Best PCC: {best_metrics['pearson_correlation']:.4f}")
            print(f"Best SCC: {best_metrics['spearman_correlation']:.4f}")

    return history, best_metrics