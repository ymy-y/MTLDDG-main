import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from .model import ProteinDataset
import os
import joblib


def load_and_preprocess_data(train_file, val_file, batch_size=512):
    train_data = pd.read_csv(train_file, index_col=0)
    val_data = pd.read_csv(val_file, index_col=0)

    non_feature_cols = ['EC_NUMBER','SEQUENCE_LENGTH','PROTEIN','SUBSTITUTION','ORGANISM','UNIPROTKB','wt_seq','mut_seq']

    if 'DDG' not in train_data.columns:
        raise ValueError("no 'DDG' ")
    
    train_labels = pd.DataFrame(
        train_data['DDG'].values,
        index=train_data.index,
        columns=['DDG']
    )
    val_labels = pd.DataFrame(
        val_data['DDG'].values,
        index=val_data.index,
        columns=['DDG']
    )
    
    feature_cols = [col for col in train_data.columns if col not in non_feature_cols]
    train_features = train_data[feature_cols]
    val_features = val_data[feature_cols]
    
    print(f"Number of feature columns: {len(feature_cols)}")
    print(f"First 5 ddG_ML in training set: {train_labels.head().values.flatten()}")
    print(f"First 5 ddG_ML in validation set: {val_labels.head().values.flatten()}")

    
    feature_scaler = StandardScaler()
    train_features_scaled = feature_scaler.fit_transform(train_features)
    val_features_scaled = feature_scaler.transform(val_features)

    
    label_scaler = StandardScaler()
    train_labels_scaled = label_scaler.fit_transform(train_labels.values)
    val_labels_scaled = label_scaler.transform(val_labels.values)

    train_dataset = ProteinDataset(train_features_scaled, train_labels_scaled, feature_file=train_file)
    val_dataset = ProteinDataset(val_features_scaled, val_labels_scaled, feature_file=val_file)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=0)

    return train_loader, val_loader, label_scaler, feature_scaler, train_features.shape[1]


def load_test_data(test_file, batch_size, label_scaler, feature_scaler):
    test_data = pd.read_csv(test_file, index_col=0)
    

    non_feature_cols = ['EC_NUMBER','SEQUENCE_LENGTH','PROTEIN','SUBSTITUTION','ORGANISM','UNIPROTKB','wt_seq','mut_seq']
    
 
    if 'DDG' not in test_data.columns:
        raise ValueError("no 'DDG' ")
    
    test_labels = pd.DataFrame(
        test_data['DDG'].values,
        index=test_data.index,
        columns=['DDG']
    )
    

    feature_cols = [col for col in test_data.columns if col not in non_feature_cols]
    test_features = test_data[feature_cols]
    
    print(f"First 5 DDG in test set: {test_labels.head().values.flatten()}")
  
    test_features_scaled = feature_scaler.transform(test_features)
    
    test_labels_scaled = label_scaler.transform(test_labels.values)
    test_dataset = ProteinDataset(test_features_scaled, test_labels_scaled, feature_file=test_file)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    return test_loader, test_features.shape[1]
