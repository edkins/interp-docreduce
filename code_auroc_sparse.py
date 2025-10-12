import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch
import transformers

from code_reload import reload_activations_np

LAYER=13

def abs_roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    auc = roc_auc_score(y_true, y_score)
    return max(float(auc), float(1-auc))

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
    X, y = reload_activations_np(4, quick_for_testing=True)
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

    y = y == 3  # only care about commented_code vs not

    n_rounds = 5

    print("Multiplying matrix")
    X_gate = X @ gate_matrix.T
    X_train = np.array(X_gate)
    coeffs = np.zeros((n_rounds, X_gate.shape[1]), dtype=np.float32)
    print("Done")
    for i in range(n_rounds):
        clf = LogisticRegression(penalty="l1", solver="saga", C=0.1)
        print("Fitting logistic regression")
        clf.fit(X_train, y)
        print("Done")
        y_score = clf.decision_function(X_gate)
        print("Gate LR AUROC", roc_auc_score(y, y_score))
        for j in np.argsort(np.abs(clf.coef_))[0,::-1][:20]:
            print(f"{j:4d} {clf.coef_[0,j]:.4f}    ", end="")
        print()

        coeffs[i] = clf.coef_[0]
        coef_normalized = clf.coef_[0] / np.linalg.norm(clf.coef_[0])
        projection = X_train @ coef_normalized
        X_train -= np.outer(projection, coef_normalized)
        print("Removed projection")
        # print(clf.predict_proba(X_gate))

    for i in range(n_rounds):
        for j in range(i+1):
            print(f"Coeff {i} vs {j} dot", np.dot(coeffs[i], coeffs[j]))
        

if __name__ == "__main__":
    main()