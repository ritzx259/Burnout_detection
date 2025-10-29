import argparse
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except Exception:
    HAS_CAT = False

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Utilities
def find_label_column(df: pd.DataFrame) -> str:
    cand = [c for c in df.columns if 'burnout' in c.lower()]
    if not cand:
        raise ValueError("Could not find a label column. Use --label to specify it.")
    return cand[0]

def drop_junk_columns(df: pd.DataFrame) -> pd.DataFrame:
    drop_like = [c for c in df.columns if re.search(r"id|uuid|timestamp|date|time", c, re.I)]
    df = df.drop(columns=drop_like, errors="ignore")
    nunique = df.nunique(dropna=False)
    near_const = nunique[nunique <= 1].index.tolist()
    if near_const:
        df = df.drop(columns=near_const, errors="ignore")
    return df

def coerce_target(y: pd.Series):
    if y.dtype.kind in "biufc":
        uniq = np.unique(y.dropna())
        if len(uniq) <= 25:
            mapping = {val: i for i, val in enumerate(np.sort(uniq))}
            return y.map(mapping).astype(int).values, len(uniq)
        else:
            bins = np.quantile(y.dropna(), [0, 1/3, 2/3, 1])
            return np.digitize(y, bins[1:-1]).astype(int), 3
    else:
        y_str = y.astype(str).str.strip()
        uniq = sorted(y_str.dropna().unique())
        mapping = {val: i for i, val in enumerate(uniq)}
        return y_str.map(mapping).fillna(0).astype(int).values, len(uniq)

def split_features(df: pd.DataFrame, label_col: str):
    return df.drop(columns=[label_col]), df[label_col]

def preprocess_tabular(X_train, X_val, X_test):
    cat_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    for c in cat_cols:
        X_train[c].fillna("NA", inplace=True)
        X_val[c].fillna("NA", inplace=True)
        X_test[c].fillna("NA", inplace=True)

    for c in num_cols:
        med = X_train[c].median()
        X_train[c].fillna(med, inplace=True)
        X_val[c].fillna(med, inplace=True)
        X_test[c].fillna(med, inplace=True)

    # Encode cats
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if cat_cols:
        X_train_cat = enc.fit_transform(X_train[cat_cols])
        X_val_cat = enc.transform(X_val[cat_cols])
        X_test_cat = enc.transform(X_test[cat_cols])
    else:
        X_train_cat = np.empty((len(X_train), 0))
        X_val_cat = np.empty((len(X_val), 0))
        X_test_cat = np.empty((len(X_test), 0))

    scaler = StandardScaler()
    if num_cols:
        X_train_num = scaler.fit_transform(X_train[num_cols])
        X_val_num = scaler.transform(X_val[num_cols])
        X_test_num = scaler.transform(X_test[num_cols])
    else:
        X_train_num = np.empty((len(X_train), 0))
        X_val_num = np.empty((len(X_val), 0))
        X_test_num = np.empty((len(X_test), 0))

    Xtr = np.hstack([X_train_num, X_train_cat]).astype(np.float32)
    Xva = np.hstack([X_val_num, X_val_cat]).astype(np.float32)
    Xte = np.hstack([X_test_num, X_test_cat]).astype(np.float32)
    return Xtr, Xva, Xte

# MLP Model
class TabDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

class MLP3(nn.Module):
    def __init__(self, in_dim, num_classes, hidden=256, p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, num_classes)
        )
    def forward(self, x): return self.net(x)

def train_mlp(Xtr, ytr, Xva, yva, in_dim, num_classes, epochs=30, hidden=256, p=0.1, lr=1e-3):
    import matplotlib.pyplot as plt
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MLP3(in_dim, num_classes, hidden, p).to(device)

    # class weighting for imbalance
    weights = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    train_loader = DataLoader(TabDataset(Xtr, ytr), batch_size=64, shuffle=True)
    val_loader   = DataLoader(TabDataset(Xva, yva), batch_size=128, shuffle=False)

    best_f1, best_state = -1.0, None
    hist_train_loss, hist_val_loss = [], []
    hist_train_acc,  hist_val_acc  = [], []

    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            preds = logits.argmax(1)
            correct += (preds == yb).sum().item()
            total   += yb.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        train_acc  = correct / total

        # ----------------- Validate -----------------
        model.eval()
        running_vloss, vcorrect, vtotal = 0.0, 0, 0
        all_p, all_t = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                vloss  = criterion(logits, yb)
                running_vloss += vloss.item() * xb.size(0)

                vpreds = logits.argmax(1)
                vcorrect += (vpreds == yb).sum().item()
                vtotal   += yb.size(0)

                all_p.append(vpreds.cpu().numpy())
                all_t.append(yb.cpu().numpy())

        val_loss = running_vloss / len(val_loader.dataset)
        val_acc  = vcorrect / vtotal
        f1m      = f1_score(np.concatenate(all_t), np.concatenate(all_p), average="macro")

        # store history
        hist_train_loss.append(train_loss)
        hist_val_loss.append(val_loss)
        hist_train_acc.append(train_acc)
        hist_val_acc.append(val_acc)

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Val F1: {f1m:.4f}")
            # Save best model
        if f1m > best_f1:
            best_f1  = f1m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)

    epochs_range = range(1, epochs + 1)

    # Accuracy
    plt.figure()
    plt.plot(epochs_range, hist_train_acc, label="Train Accuracy")
    plt.plot(epochs_range, hist_val_acc,   label="Val Accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.show()

    plt.figure()
    plt.plot(epochs_range, hist_train_loss, label="Train Loss")
    plt.plot(epochs_range, hist_val_loss,   label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.show()

    return model



def predict_proba_mlp(model, X):
    device = next(model.parameters()).device
    loader = DataLoader(TabDataset(X, np.zeros(len(X))), batch_size=256, shuffle=False)
    model.eval(); probs = []
    with torch.no_grad():
        for xb,_ in loader:
            pr = torch.softmax(model(xb.to(device)), dim=1).cpu().numpy()
            probs.append(pr)
    return np.vstack(probs)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df = drop_junk_columns(df)

    label_col = args.label if args.label else find_label_column(df)
    X_df, y_raw = split_features(df, label_col)
    y, num_classes = coerce_target(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.2, stratify=y, random_state=42)
    Xtr, Xva, Xte = preprocess_tabular(X_train.copy(), X_test.copy(), X_test.copy())

    in_dim = Xtr.shape[1]

    # XGBoost
    if HAS_XGB:
        xgb = XGBClassifier(n_estimators=1000, max_depth=6, learning_rate=0.03,
                            subsample=0.9, colsample_bytree=0.9,
                            objective="multi:softprob", num_class=num_classes,
                            eval_metric="mlogloss", n_jobs=-1)
        xgb.fit(Xtr, y_train)
        pred = xgb.predict(Xte)
        print("XGBoost Accuracy:", accuracy_score(y_test, pred))
        print("XGBoost F1-macro:", f1_score(y_test, pred, average="macro"))

    # CatBoost
    if HAS_CAT:
        cat = CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.03,
                                 loss_function="MultiClass", verbose=False)
        cat.fit(Xtr, y_train)
        pred = cat.predict(Xte)
        print("CatBoost Accuracy:", accuracy_score(y_test, pred))
        print("CatBoost F1-macro:", f1_score(y_test, pred, average="macro"))

    # MLP
    mlp = train_mlp(Xtr, y_train, Xtr, y_train, in_dim, num_classes, epochs=args.epochs)
    pred = predict_proba_mlp(mlp, Xte).argmax(1)
    print("MLP Accuracy:", accuracy_score(y_test, pred))
    print("MLP F1-macro:", f1_score(y_test, pred, average="macro"))
    print(classification_report(y_test, pred, digits=4))

if __name__ == "__main__":
    import sys
    sys.argv = [
        "train_burnout_ver2.py",
        "--csv", "/Users/ritzmk/Documents/research _paper/mental_health_workplace_survey.csv",
        "--epochs", "5000"
    ]
    main()