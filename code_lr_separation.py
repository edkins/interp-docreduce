import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
import torch
import transformers

from code_reload import reload_activations_np, reload_tokens_np

LAYER=13

@torch.no_grad()
def main():
    print("Loading...")
    X, y = reload_activations_np(4, quick_for_testing=False)
    print("Done.")

    n_three = np.sum(y==3)
    keeps3 = np.where(y==3)[0]
    keeps0 = np.random.choice(np.where(y==0)[0], size=n_three, replace=False)
    keeps = np.concatenate([keeps3, keeps0])
    lr_gate = LogisticRegression(penalty=None)
    lr_gate.fit(X[keeps], y[keeps] == 3)
    
    coef_norm = lr_gate.coef_[0,:] / np.linalg.norm(lr_gate.coef_[0,:])
    projections = coef_norm @ X[keeps].T

    plt.figure()
    plt.title("Logistic Regression Projections")
    plt.xlabel("Projection Value")
    plt.ylabel("Frequency")
    plt.hist(projections[:len(keeps3)], bins=300, range=(-2,2), alpha=0.5, label="code")
    plt.hist(projections[len(keeps3):], bins=300, range=(-2,2), alpha=0.5, label="commented_code")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()