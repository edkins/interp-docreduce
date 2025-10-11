import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import matplotlib.pyplot as plt

from code_reload import reload_activations_np

def main():
    print("Loading...")
    X, y = reload_activations_np(4)
    print("Done.")

    classes = ["code", "comments", "strings", "commented_code"]
    for i,clazz in enumerate(classes):
        print(f"ORIGINAL {clazz} n={np.sum(y==i)}")

    balance = True

    if balance:
        indices = []
        for i in range(4):
            indices.append(np.random.choice(np.where(y==i)[0], size=5000, replace=False))
        indices_subset = np.concatenate(indices)
    else:
        indices_subset = np.random.choice(np.arange(X.shape[0]), size=20000, replace=False)
    X = X[indices_subset]
    y = y[indices_subset]
    lda2 = LinearDiscriminantAnalysis(n_components=2)
    X2 = lda2.fit_transform(X, y)
    lda3 = LinearDiscriminantAnalysis(n_components=2)
    X3 = lda3.fit_transform(X, (y == 1) + (y == 3)*2)
    fig, ax = plt.subplots(1,2, figsize=(20,10), squeeze=False)
    for i,clazz in enumerate(classes):
        size = 5 if (i == 3 and not balance) else 2
        print(f"SUBSET {clazz} n={np.sum(y==i)}")
        ax[0,0].scatter(X2[y==i,0], X2[y==i,1], s=size, alpha=0.5, label=clazz)
        ax[0,1].scatter(X3[y==i,0], X3[y==i,1], s=size, alpha=0.5, label=clazz)
    ax[0,0].legend()
    ax[0,1].legend()
    ax[0,0].set_title("LinearDiscriminantAnalysis (all 4 classes)")
    ax[0,1].set_title("LinearDiscriminantAnalysis (commented_code vs comments all else)")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()