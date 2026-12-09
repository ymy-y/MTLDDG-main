import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']  
plt.rcParams['axes.unicode_minus'] = False

def plot_model_results(history, save_path=None):

    plt.figure(figsize=(15, 5))
    

    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(history['r2'], label='R²')
    plt.plot(history['rmse'], label='RMSE')
    plt.title('R² and RMSE Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    

    plt.subplot(1, 3, 3)
    plt.plot(history['pearson_correlation'], label='Pearson', color='blue')
    plt.plot(history['spearman_correlation'], label='Spearman', color='orange')
    plt.title('Correlation Coefficient Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Correlation')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close() 