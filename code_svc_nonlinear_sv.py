import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE, LocallyLinearEmbedding
from sklearn.decomposition import PCA
from sklearn.svm import SVC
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

    # resid post attention
    print("Fitting SVC...")
    # svc = SVC(kernel="rbf", max_iter=3000, gamma=1e-6)
    svc = SVC(kernel="poly", max_iter=5000, gamma=1e-6, degree=3)
    svc.fit(X, y == 3)
    print("Done.")
    decision_function = svc.decision_function(X)
    c = (np.abs(decision_function) <= 1.03)  # 1 + 1e-15
    support_vector_indices = c.nonzero()[0]
    pca = PCA(n_components=1)
    transformed = pca.fit_transform(X)[:,0]

    # svi_reducer = TSNE(n_components=2, verbose=2, perplexity=30, max_iter=4000)
    print("Reducing SVC support vectors...")
    svi_reducer = LocallyLinearEmbedding(n_components=2, n_neighbors=500, method="standard")
    # svi_reducer = UMAP(n_components=2, random_state=42, verbose=True)
    # svi_reducer = PCA(n_components=2)
    # print(svi_reducer.explained_variance_ratio_)
    svi_embedded = svi_reducer.fit_transform(X[support_vector_indices])
    print("Done.")
    is_comment = y[support_vector_indices] == 3

    fig, ax = plt.subplots(1, 2, figsize=(20,10))
    s = 4
    ax[0].set_ylabel("Decision function")
    ax[0].set_xlabel("PCA Component")
    ax[0].hlines(0, color='gray', linestyle='dashed', alpha=0.5, xmin=-1000, xmax=1000)
    colors = [("red" if yv==3 else "blue") if sv else "grey" for sv,yv in zip(c,y)]
    ax[0].scatter(transformed[:n_code], decision_function[:n_code], alpha=0.5, s=s, label="code", c=colors[:n_code])
    ax[0].scatter(transformed[n_code:], decision_function[n_code:], alpha=0.5, s=s, label="commented_code", c=colors[n_code:])
    ax[0].set_title(f"Support vectors")
    ax[1].scatter(svi_embedded[~is_comment, 0], svi_embedded[~is_comment, 1], alpha=0.5, s=s, c=["blue"] * (~is_comment).sum(), label="code")
    ax[1].scatter(svi_embedded[is_comment, 0], svi_embedded[is_comment, 1], alpha=0.5, s=s, c=["red"] * is_comment.sum(), label="commented_code")
    ax[1].set_title("Feedforward Input")
    ax[1].legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()