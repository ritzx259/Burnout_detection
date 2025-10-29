import argparse
import os
import re
import numpy as np
import pandas as pd
from typing import Tuple

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

def find_label_column(df: pd.DataFrame) -> str:
    cand = [c for c in df.columns if 'burnout' in c.lower()]
    if not cand:
        raise ValueError("Could not find a label column. Use --label to specify it.")
    return cand[0]

def coerce_target(y: pd.Series) -> Tuple[np.ndarray, int, bool]:
    if y.dtype.kind in "biufc":
        uniq = np.unique(y.dropna())
        if len(uniq) <= 10:
            uniq_sorted = np.sort(uniq)
            mapping = {val: i for i, val in enumerate(uniq_sorted)}
            y_enc = y.map(mapping).astype(int).values
            return y_enc, len(uniq_sorted), True
        else:
            bins = np.quantile(y.dropna(), [0, 1/3, 2/3, 1])
            y_enc = np.digitize(y, bins[1:-1])
            return y_enc, 3, True
    else:
        y_str = y.astype(str).str.strip()
        uniq = sorted(y_str.dropna().unique())
        mapping = {val: i for i, val in enumerate(uniq)}
        y_enc = y_str.map(mapping).fillna(0).astype(int).values
        return y_enc, len(uniq), True

def split_features(df: pd.DataFrame, label_col: str):
    X = df.drop(columns=[label_col])
    y = df[label_col]
    return X, y

def preprocess_tabular(X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame):
    cat_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()

    X_train[cat_cols] = X_train[cat_cols].fillna("NA")
    X_val[cat_cols]   = X_val[cat_cols].fillna("NA")
    X_test[cat_cols]  = X_test[cat_cols].fillna("NA")

    X_train[num_cols] = X_train[num_cols].fillna(X_train[num_cols].median())
    X_val[num_cols]   = X_val[num_cols].fillna(X_train[num_cols].median())
    X_test[num_cols]  = X_test[num_cols].fillna(X_train[num_cols].median())

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if cat_cols:
        X_train_cat = enc.fit_transform(X_train[cat_cols])
        X_val_cat   = enc.transform(X_val[cat_cols])
        X_test_cat  = enc.transform(X_test[cat_cols])
    else:
        X_train_cat = np.empty((len(X_train), 0))
        X_val_cat   = np.empty((len(X_val), 0))
        X_test_cat  = np.empty((len(X_test), 0))

    scaler = StandardScaler()
    if num_cols:
        X_train_num = scaler.fit_transform(X_train[num_cols])
        X_val_num   = scaler.transform(X_val[num_cols])
        X_test_num  = scaler.transform(X_test[num_cols])
    else:
        X_train_num = np.empty((len(X_train), 0))
        X_val_num   = np.empty((len(X_val), 0))
        X_test_num  = np.empty((len(X_test), 0))

    Xtr = np.hstack([X_train_num, X_train_cat]).astype(np.float32)
    Xva = np.hstack([X_val_num, X_val_cat]).astype(np.float32)
    Xte = np.hstack([X_test_num, X_test_cat]).astype(np.float32)

    feature_info = {"n_features": Xtr.shape[1]}
    return Xtr, Xva, Xte, feature_info

class TabDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y.astype(np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class MLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden: int = 128, p: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)

@torch.no_grad()
def eval_model(model, loader, device):
    model.eval()
    all_preds = []
    all_true = []
    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_true.append(yb.numpy())
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_preds)
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro")
    return acc, f1m, y_true, y_pred

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    drop_like = [c for c in df.columns if re.search(r"id|uuid|timestamp|date", c, re.I)]
    if drop_like:
        df = df.drop(columns=drop_like)

    label_col = args.label if args.label else find_label_column(df)

    X, y_raw = split_features(df, label_col)
    y, num_classes, _ = coerce_target(y_raw)

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

    Xtr, Xva, Xte, info = preprocess_tabular(X_train.copy(), X_val.copy(), X_test.copy())
    in_dim = info["n_features"]

    train_ds = TabDataset(Xtr, y_train)
    val_ds   = TabDataset(Xva, y_val)
    test_ds  = TabDataset(Xte, y_test)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(in_dim=in_dim, num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_f1 = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_acc, val_f1, _, _ = eval_model(model, val_loader, device)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch:02d} | train_loss={tr_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}")

    if best_state:
        model.load_state_dict(best_state)

    test_acc, test_f1, y_true, y_pred = eval_model(model, test_loader, device)
    print("\n=== Test Performance ===")
    print(f"Accuracy: {test_acc:.4f}")
    print(f"F1-macro: {test_f1:.4f}")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, digits=4))

if __name__ == "__main__":
    main()
