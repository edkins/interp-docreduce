import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE, LocallyLinearEmbedding
from sklearn.decomposition import PCA
from sklearn.svm import SVC, LinearSVC
import torch

from code_reload import reload_activations_np

LAYER=13
DODGY_NEURON=1038   # very large neuron that messes things up

@torch.no_grad()
def main():
    print("Loading...")
    X, y = reload_activations_np(4, quick_for_testing=False, place="residpa")
    print("Done.")

    n_three = np.sum(y==3)
    keeps3 = np.where(y==3)[0]
    keeps0 = np.random.choice(np.where(y==0)[0], size=n_three, replace=False)
    keeps = np.concatenate([keeps0, keeps3])

    X = X[keeps]
    y = y[keeps]
    dodgy_size = np.array(X[:,DODGY_NEURON])
    n_code = len(keeps0)

    X[:,DODGY_NEURON] /= 100
    print("X shape: ", X.shape)

    # resid post attention
    print("Fitting linear SVC...")
    lsvc = LinearSVC()
    lsvc.fit(X, y == 3)
    print("Done.")
    linear_decision_function = lsvc.decision_function(X)
    print("Fitting nonlinear SVC...")
    # svc = SVC(kernel="rbf", max_iter=3000, gamma=1e-6)
    svc = SVC(kernel="poly", max_iter=5000, gamma=1e-6, degree=3)
    svc.fit(X, y == 3)
    print("Done.")
    decision_function = svc.decision_function(X)
    c = (np.abs(decision_function) <= 1.03)  # 1 + 1e-15

    fig, ax = plt.subplots(1, 2, figsize=(20,10), squeeze=False)
    s = 4
    ax[0,0].set_xlabel("Decision function (linear)")
    ax[0,0].set_ylabel("Decision function (nonlinear)")
    ax[0,0].hlines(0, color='gray', linestyle='dashed', alpha=0.5, xmin=-30, xmax=30)
    colors = [("red" if yv==3 else "blue") if sv else "grey" for sv,yv in zip(c,y)]
    ax[0,0].scatter(linear_decision_function[:n_code], decision_function[:n_code], alpha=0.5, s=s, label="code", c=colors[:n_code])
    ax[0,0].scatter(linear_decision_function[n_code:], decision_function[n_code:], alpha=0.5, s=s, label="commented_code", c=colors[n_code:])
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()