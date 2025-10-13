from matplotlib import pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
import torch
from sklearn.metrics import pairwise_distances

from code_reload import reload_activations_np

LAYER=13
DODGY_NEURON=1038   # very large neuron that messes things up

@torch.no_grad()
def main():
    print("Loading...")
    X, y = reload_activations_np(4, quick_for_testing=False, place="residpa")
    print("Done.")

    n_three = min(np.sum(y==3), 2000)
    keeps3 = np.random.choice(np.where(y==3)[0], size=n_three, replace=False)
    keeps0 = np.random.choice(np.where(y==0)[0], size=n_three, replace=False)
    keeps = np.concatenate([keeps0, keeps3])

    X = X[keeps]
    y = y[keeps]

    X[:,DODGY_NEURON] /= 100
    print("X shape: ", X.shape)

    pca = PCA(n_components=min(400, X.shape[0]))
    X = pca.fit_transform(X)
    print(f"Cumulative explained variance (all {X.shape[1]} kept PCA components): ", np.sum(pca.explained_variance_ratio_))

    X = StandardScaler().fit_transform(X)

    print("Fitting nonlinear SVC...")
    # svc = SVC(kernel="rbf", max_iter=6000, gamma="scale", C=1)
    svc = SVC(kernel="rbf", max_iter=6000, gamma="scale", C=3)
    svc.fit(X, y == 3)
    print("Done.")
    decision_function = svc.decision_function(X)
    c = (np.abs(decision_function) <= 1 + 1e-6)

    support_vectors = svc.support_vectors_
    support_y = svc.decision_function(support_vectors) > 0
    support_0 = support_vectors[~support_y]
    support_3 = support_vectors[support_y]
    
    print("Support vectors 0/3: ", support_0.shape, support_3.shape)
    print("Plotting distance matrix...")
    distance_matrix = pairwise_distances(support_0, support_3)
    print("Done.")
    plt.hist(distance_matrix.flatten(), bins=100)
    plt.title("Distances between support vectors of class 0 and class 3")
    plt.show()

if __name__ == "__main__":
    main()