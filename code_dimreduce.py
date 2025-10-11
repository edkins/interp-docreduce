import numpy as np
from sklearn.manifold import TSNE
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import matplotlib.pyplot as plt

from code_reload import reload_activations_np

def main():
    print("Loading...")
    X, y = reload_activations_np(3)
    print("Done.")
    print("n_tokens", y.shape, "n_comment", y.sum())

    indices_subset = np.random.choice(np.arange(X.shape[0]), size=20000, replace=False)
    X = X[indices_subset]
    y = y[indices_subset]
    tsne = TSNE(n_components=2, verbose=2, max_iter=2000)
    X2 = tsne.fit_transform(X)
    lda = LinearDiscriminantAnalysis(n_components=2)
    X3 = lda.fit_transform(X, y)
    fig, ax = plt.subplots(1,2, figsize=(20,10), squeeze=False)
    ax[0,0].scatter(X2[y==0,0], X2[y==0,1], s=2, alpha=0.5, label="code")
    ax[0,0].scatter(X2[y==1,0], X2[y==1,1], s=2, alpha=0.5, label="comments")
    ax[0,0].scatter(X2[y==2,0], X2[y==2,1], s=2, alpha=0.5, label="strings")
    ax[0,0].legend()
    ax[0,1].scatter(X3[y==0,0], X3[y==0,1], s=2, alpha=0.5, label="code")
    ax[0,1].scatter(X3[y==1,0], X3[y==1,1], s=2, alpha=0.5, label="comments")
    ax[0,1].scatter(X3[y==2,0], X3[y==2,1], s=2, alpha=0.5, label="strings")
    ax[0,1].legend()
    ax[0,0].set_title("t-SNE")
    ax[0,1].set_title("LinearDiscriminantAnalysis")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()