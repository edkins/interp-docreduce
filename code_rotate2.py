from matplotlib import pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC, LinearSVC
import torch
from torch.nn import Module, Linear, PairwiseDistance, Parameter

from code_reload import reload_activations_np

LAYER=13
DODGY_NEURON=1038   # very large neuron that messes things up

class Rotator(Module):
    def __init__(self, n_features: int, xs: torch.Tensor, fixed_vec: torch.Tensor):
        super().__init__()
        self.xs = Parameter(xs.detach().clone(), requires_grad=False)
        self.fixed_vec = Parameter(fixed_vec.detach().clone(), requires_grad=False)
        self.rotation = Linear(n_features, 1, bias=False)
        self.pwd = PairwiseDistance()
        self.eye = Parameter(torch.eye(2), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rotation(x)
    
    def loss(self) -> torch.Tensor:
        xs_proj = self.rotation(self.xs)
        # scatter = torch.linalg.norm(xs_proj - xs_proj.mean(), ord=4, dim=0) / xs_proj.shape[0] / 5
        scatter = torch.linalg.norm(xs_proj - xs_proj.mean(), ord=4, dim=0) / torch.linalg.norm(xs_proj - xs_proj.mean(), ord=2, dim=0) * 0.1
        orthogonality = (torch.norm(self.rotation.weight[0]) - 1) ** 2 + torch.abs(torch.dot(self.rotation.weight[0], self.fixed_vec))
        return orthogonality - scatter

def train_rotator(rotator: Rotator, n_epochs: int, lr: float) -> None:
    optimizer = torch.optim.Adam(rotator.parameters(), lr=lr)
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        loss = rotator.loss()
        loss.backward()
        optimizer.step()
        if epoch % 200 == 0 or epoch == n_epochs - 1:
            print(f"Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.4f}, Orthogonality: {(torch.norm(rotator.rotation.weight[0]) - 1) ** 2 + torch.abs(torch.dot(rotator.rotation.weight[0], rotator.fixed_vec)).item():.4f}")

def train_and_extract(sv: np.ndarray, n_epochs: int, lr: float, initial: np.ndarray) -> np.ndarray:
    rotator = Rotator(sv.shape[1], torch.tensor(sv, dtype=torch.float32), torch.tensor(initial, dtype=torch.float32)).cuda()
    train_rotator(rotator, n_epochs, lr)
    return rotator.rotation.weight.detach().cpu().numpy().T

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

    svc = SVC(kernel="linear")
    svc.fit(X, y == 3)
    X_svc = svc.decision_function(X)
    v0 = svc.coef_.flatten()
    v0 = v0 / np.linalg.norm(v0)
    # projections = v0 @ X.T
    # remainder = X - projections.reshape(-1,1) * v0.reshape(1,-1)
    # pca = PCA(n_components=1)
    # pca.fit(remainder)
    # v1 = pca.components_[0]
    # v1 = v1 / np.linalg.norm(v1)
    # print(v0.shape, v1.shape)

    # X = StandardScaler().fit_transform(X)
    sv_keep = svc.support_vectors_[svc.decision_function(svc.support_vectors_) < 0]
    rotation = train_and_extract(sv_keep, n_epochs=50000, lr=0.001, initial=v0)
    X_rotated = X @ rotation

    plt.figure(figsize=(8, 6))
    plt.scatter(X_svc[y==0], X_rotated[y==0], s=5, alpha=0.5, label='code (0)')
    plt.scatter(X_svc[y==3], X_rotated[y==3], s=5, alpha=0.5, label='commented_code (3)')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()