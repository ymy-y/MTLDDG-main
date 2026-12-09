import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from Z3.utils.dataset import ProteinDataset

def _infer_feature_cols(df: pd.DataFrame):
    digit_cols = [c for c in df.columns if isinstance(c, str) and c.isdigit()]
    if len(digit_cols) >= 256:
        return sorted(digit_cols, key=lambda x: int(x))

    exclude = {"DDG", "ddG_ML", "index"}
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]

def load_and_preprocess_data_ec1_6(train_file, val_file, batch_size=512, label_col="DDG"):
    train_data = pd.read_csv(train_file, index_col=0)
    val_data = pd.read_csv(val_file, index_col=0)

    if label_col not in train_data.columns or label_col not in val_data.columns:
        raise ValueError(f"Label column '{label_col}' not found")

    feature_cols = _infer_feature_cols(train_data)
    if not feature_cols:
        raise ValueError("No feature columns identified (expected numeric columns named 0..1023)")

    train_features = train_data[feature_cols]
    val_features = val_data[feature_cols]
    train_labels = train_data[[label_col]]
    val_labels = val_data[[label_col]]

    print(f"Number of feature columns: {len(feature_cols)} (example: {feature_cols[:3]} ... {feature_cols[-3:]})")
    print(f"First 5 {label_col} values in training set: {train_labels.head().values.flatten()}")
    print(f"First 5 {label_col} values in validation set: {val_labels.head().values.flatten()}")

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

def load_test_data_ec1_6(test_file, batch_size, label_scaler, feature_scaler, label_col="DDG"):
    test_data = pd.read_csv(test_file, index_col=0)
    if label_col not in test_data.columns:
        raise ValueError(f"Label column '{label_col}' not found in test set")

    feature_cols = _infer_feature_cols(test_data)
    if not feature_cols:
        raise ValueError("No feature columns identified (expected numeric columns named 0..1023)")

    test_features = test_data[feature_cols]
    test_labels = test_data[[label_col]]
    print(f"First 5 {label_col} values in test set: {test_labels.head().values.flatten()}")

    test_features_scaled = feature_scaler.transform(test_features)
    test_labels_scaled = label_scaler.transform(test_labels.values)
    test_dataset = ProteinDataset(test_features_scaled, test_labels_scaled, feature_file=test_file)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=0)
    return test_loader, test_features.shape[1]