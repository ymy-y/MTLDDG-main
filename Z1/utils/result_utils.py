import os

def save_training_results(history, save_path='D:/111/results'):
    # Prepare result data
    final_results = {
        'final_train_loss': history['train_loss'][-1],
        'final_val_loss': history['val_loss'][-1],
        'final_r2': history['r2'][-1],
        'final_rmse': history['rmse'][-1],
        'final_pcc': history['pearson_correlation'][-1],
        'final_scc': history['spearman_correlation'][-1],
        'best_r2': max(history['r2']),
        'best_rmse': min(history['rmse']),
        'best_pcc': max(history['pearson_correlation']),
        'best_scc': max(history['spearman_correlation']),
        'best_val_loss': min(history['val_loss'])
    }
    
    # Create output directory
    os.makedirs(save_path, exist_ok=True)
    
    # Write results to txt file with UTF-8 encoding
    with open(os.path.join(save_path, 'final_results.txt'), 'w', encoding='utf-8') as f:
        f.write("Training Summary\n")
        f.write("-" * 20 + "\n")
        f.write("\nFinal Performance:\n")
        f.write(f"Train Loss: {final_results['final_train_loss']:.4f}\n")
        f.write(f"Validation Loss: {final_results['final_val_loss']:.4f}\n")
        f.write(f"R²: {final_results['final_r2']:.4f}\n")
        f.write(f"RMSE: {final_results['final_rmse']:.4f}\n")
        f.write(f"PCC: {final_results['final_pcc']:.4f}\n")
        f.write(f"SCC: {final_results['final_scc']:.4f}\n")
        f.write("\nBest Performance:\n")
        f.write(f"Best R²: {final_results['best_r2']:.4f}\n")
        f.write(f"Best RMSE: {final_results['best_rmse']:.4f}\n")
        f.write(f"Best PCC: {final_results['best_pcc']:.4f}\n")
        f.write(f"Best SCC: {final_results['best_scc']:.4f}\n")
        f.write(f"Best Validation Loss: {final_results['best_val_loss']:.4f}\n")
    
    return final_results