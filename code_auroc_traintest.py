import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import torch
import transformers

from code_reload import reload_activations_np

LAYER=13

@torch.no_grad()
def main():
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto",
    )
    gate_matrix = model.model.layers[LAYER].mlp.gate_proj.weight.float().cpu().numpy()
    model = None

    np.random.seed(42)
    random_matrix = np.random.randn(*gate_matrix.shape).astype(np.float32)

    print("Loading...")
    X, y = reload_activations_np(4, quick_for_testing=False)
    print("Done.")

    classes = ["code", "comments", "strings", "commented_code"]
    for i,clazz in enumerate(classes):
        print(f"ORIGINAL {clazz} n={np.sum(y==i)}")

    indices_subset = np.where(np.logical_or(y == 0, y == 3))[0]    # only code and commented_code
    X = X[indices_subset]
    y = y[indices_subset]

    n_three = np.sum(y==3)
    indices_subset = np.concatenate([np.where(y==3)[0], np.random.choice(np.where(y==0)[0], size=n_three, replace=False)])
    X = X[indices_subset]
    y = y[indices_subset]
    for i,clazz in enumerate(classes):
        print(f"SUBSET {clazz} n={np.sum(y==i)}")

    y = y == 3    # commented_code vs code

    X_gate = X @ gate_matrix.T

    Xr_train, Xr_test, X_train, X_test, y_train, y_test = train_test_split(X, X_gate, y, train_size=0.8, random_state=42)
    print(f"Train n={len(y_train)}, test n={len(y_test)}")

    lr_resid = LogisticRegression(penalty=None)
    lr_resid.fit(Xr_train, y_train)
    y_pred = lr_resid.predict_proba(Xr_test)[:,1]
    auc = roc_auc_score(y_test, y_pred)
    print(f"Residual AUC {max(auc,1-auc):.4f}")

    lr_gate = LogisticRegression(penalty=None)
    lr_gate.fit(X_train, y_train)
    y_pred = lr_gate.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, y_pred)
    print(f"Gate AUC {max(auc,1-auc):.4f}")

    lr_resid_sparse = LogisticRegression(penalty="l1", solver="saga", C=0.003)
    lr_resid_sparse.fit(Xr_train, y_train)
    y_pred = lr_resid_sparse.predict_proba(Xr_test)[:,1]
    auc = roc_auc_score(y_test, y_pred)
    print(f"Residual sparse AUC {max(auc,1-auc):.4f}")
    for j in np.argsort(np.abs(lr_resid_sparse.coef_))[0,::-1][:20]:
        print(f"{j:4d} {lr_resid_sparse.coef_[0,j]:.4f}    ", end="")
    print()

    lr_gate_sparse = LogisticRegression(penalty="l1", solver="saga", C=0.003)
    lr_gate_sparse.fit(X_train, y_train)
    y_pred = lr_gate_sparse.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, y_pred)
    print(f"Gate sparse AUC {max(auc,1-auc):.4f}")
    for j in np.argsort(np.abs(lr_gate_sparse.coef_))[0,::-1][:20]:
        print(f"{j:4d} {lr_gate_sparse.coef_[0,j]:.4f}    ", end="")
    print()

    quality = np.abs(X_train[y_train==0,:].mean(axis=0) - X_train[y_train==1,:].mean(axis=0)) / (X_train[y_train==0,:].std(axis=0) + X_train[y_train==1,:].std(axis=0) + 1e-10)
    best = np.argsort(quality)[::-1][:20]
    for neuron in best:
        auc = roc_auc_score(y_test, X_test[:,neuron])
        print(f"Neuron {neuron:04d} AUC {max(auc,1-auc):.4f}")


if __name__ == "__main__":
    main()