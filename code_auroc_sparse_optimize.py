import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import torch
import transformers

from code_reload import reload_activations_np

LAYER=13

class ModifiedLogisticRegression(torch.nn.Module):
    def __init__(self, n_features: int, n_predictions: int):
        super().__init__()
        self.linear = torch.nn.Linear(n_features, n_predictions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(x))
    
    def loss(self, y_true: torch.Tensor) -> torch.Tensor

def abs_roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    auc = roc_auc_score(y_true, y_score)
    return max(float(auc), float(1-auc))

@torch.no_grad()
def get_gate_matrix() -> np.ndarray:
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto",
    )
    return model.model.layers[LAYER].mlp.gate_proj.weight.float().cpu().numpy()

def main():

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

    y = y == 3  # only care about commented_code vs not

    n_samples = X.shape[0]
    n_rounds = 20

    print("Multiplying matrix")
    X_gate = X @ gate_matrix.T
    X_train = np.array(X_gate)
    print("Done")

    pcas = []
    coeffs = []
    for round in range(n_rounds):
        clf = LogisticRegression(penalty="l1", solver="saga", C=0.003)
        print("Fitting logistic regression")
        clf.fit(X_train, y)
        print("Done")
        y_score = clf.decision_function(X_gate)
        print("Gate LR AUROC", roc_auc_score(y, y_score))
        for j in np.argsort(np.abs(clf.coef_))[0,::-1][:20]:
            print(f"{j:4d} {clf.coef_[0,j]:.4f}    ", end="")
        print()

        coeffs.append(clf.coef_[0])
        top = np.argsort(np.abs(clf.coef_))[0,::-1][:3]
        n_removed = 0
        for j in top:
            if np.abs(clf.coef_[0,j]) < 1e-6:
                break
            X_train[:,j] = 0.0
            n_removed += 1
        print(f"Removed top {n_removed} coords")

    # for i in range(n_rounds):
    #     for j in range(i+1):
    #         print(f"Coeff {i} vs {j} dot", np.dot(coeffs[i], coeffs[j]))

if __name__ == "__main__":
    main()