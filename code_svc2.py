import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
import torch
import transformers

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
    n_commented_code = len(keeps3)

    X[:,DODGY_NEURON] /= 100

    # resid post attention
    svc = LinearSVC()
    svc.fit(X, y == 3)
    decision_function = svc.decision_function(X)
    c = (np.abs(decision_function) <= 1 + 1e-15)
    support_vector_indices = c.nonzero()[0]
    coef_norm = svc.coef_[0,:] / np.linalg.norm(svc.coef_[0,:])
    projections = coef_norm @ X.T
    remainder = X - projections.reshape(-1,1) * coef_norm.reshape(1,-1)
    pca = PCA(n_components=1)
    transformed = pca.fit_transform(remainder)[:,0]

    svi_reducer = LinearSVC()
    svi_reducer.fit(remainder, y == 3)
    coef_norm = svi_reducer.coef_[0,:] / np.linalg.norm(svi_reducer.coef_[0,:])
    projections2 = coef_norm @ remainder.T

    fig, ax = plt.subplots(1, 2, figsize=(20,10))
    s = 4
    ax[0].set_ylabel("Projection Value")
    ax[0].set_xlabel("Remaining PCA Component")
    ax[0].hlines(0, color='gray', linestyle='dashed', alpha=0.5, xmin=-1000, xmax=1000)
    colors = [("red" if yv==3 else "blue") if sv else "grey" for sv,yv in zip(c,y)]
    ax[0].scatter(transformed[:n_code], projections[:n_code], alpha=0.5, s=s, label="code", c=colors[:n_code])
    ax[0].scatter(transformed[n_code:], projections[n_code:], alpha=0.5, s=s, label="commented_code", c=colors[n_code:])
    ax[0].set_title(f"Support vectors")
    ax[1].set_ylabel("SVC 1")
    ax[1].set_xlabel("SVC 2")
    ax[1].scatter(projections2[:n_code], projections[:n_code], alpha=0.5, s=s, c=["blue"] * n_code, label="code")
    ax[1].scatter(projections2[n_code:], projections[n_code:], alpha=0.5, s=s, c=["red"] * n_commented_code, label="commented_code")
    ax[1].set_title("Feedforward Input")
    ax[1].legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()