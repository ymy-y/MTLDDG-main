import numpy as np
import torch
import warnings
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import spearmanr, pearsonr

warnings.filterwarnings('ignore', category=RuntimeWarning)

def evaluate_metrics(actuals, predictions):

    r2 = r2_score(actuals, predictions)
    

    rmse = np.sqrt(mean_squared_error(actuals, predictions))

    try:
        pearson_corr, _ = pearsonr(actuals, predictions)
        if np.isnan(pearson_corr):
            # Fallback to numpy corrcoef
            pearson_corr = np.corrcoef(actuals, predictions)[0, 1]
    except:

        try:
            actuals_norm = actuals - np.mean(actuals)
            predictions_norm = predictions - np.mean(predictions)
            numerator = np.sum(actuals_norm * predictions_norm)
            denominator = np.sqrt(np.sum(actuals_norm**2) * np.sum(predictions_norm**2))
            pearson_corr = numerator / denominator if denominator != 0 else 0
        except:
            pearson_corr = 0
    
    try:
        spearman_corr, _ = spearmanr(actuals, predictions)
        if np.isnan(spearman_corr):
            spearman_corr = 0
    except:
        spearman_corr = 0
    
    return {
        'r2': r2,
        'rmse': rmse,
        'pearson_correlation': float(pearson_corr),
        'spearman_correlation': float(spearman_corr)
    }

def evaluate_model(model, data_loader, criterion, device):

    model.eval()
    total_loss = 0
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for features, labels in data_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            predictions.extend(outputs.cpu().numpy())
            actuals.extend(labels.cpu().numpy())
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    metrics = evaluate_metrics(actuals, predictions)
    avg_loss = total_loss / len(data_loader)
    
    return avg_loss, metrics
