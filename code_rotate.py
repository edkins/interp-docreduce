from matplotlib import pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
import torch
from torch.nn import Module, Linear, PairwiseDistance, Parameter

from code_reload import reload_activations_np

LAYER=13
DODGY_NEURON=1038   # very large neuron that messes things up

class Rotator(Module):
    def __init__(self, n_features: int, xs0: torch.Tensor, xs1: torch.Tensor):
        super().__init__()
        self.xs0 = Parameter(xs0.detach().clone(), requires_grad=False)
        self.xs1 = Parameter(xs1.detach().clone(), requires_grad=False)
        self.rotation = Linear(n_features, 2, bias=False)
        self.pwd = PairwiseDistance()
        self.eye = Parameter(torch.eye(2), requires_grad=False)
        self.decay = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rotation(x)
    
    def loss(self, x: torch.Tensor) -> torch.Tensor:
        xs0_proj = self.rotation(self.xs0)
        xs1_proj = self.rotation(self.xs1)
        dists = self.pwd(xs0_proj, xs1_proj)
        orthogonality = torch.norm(self.rotation.weight @ self.rotation.weight.T - self.eye)
        # Want to maximize distances between classes and minimize orthogonality penalty
        # return orthogonality - torch.mean(torch.log(1e-5 + dists))
        # return orthogonality - torch.log(torch.min(dists + 1e-5))
        return orthogonality - torch.linalg.norm(dists.flatten() + 1e-5, ord=-10)

def train_rotator(rotator: Rotator, X: np.ndarray, y: np.ndarray, n_epochs: int, lr: float) -> None:
    optimizer = torch.optim.Adam(rotator.parameters(), lr=lr)
    X_tensor = torch.tensor(X, dtype=torch.float32)
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        # rotator.decay = 1 + 100 * epoch / n_epochs  # decay factor
        loss = rotator.loss(X_tensor)
        loss.backward()
        optimizer.step()
        if epoch % 200 == 0 or epoch == n_epochs - 1:
            print(f"Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.4f}, Orthogonality: {torch.norm(rotator.rotation.weight @ rotator.rotation.weight.T - rotator.eye).item():.4f}, Decay factor: {rotator.decay:.4f}")

def train_and_extract(X: np.ndarray, y: np.ndarray, n_epochs: int, lr: float, initial: list|None) -> np.ndarray:
    rotator = Rotator(X.shape[1], torch.tensor(X[y==0]), torch.tensor(X[y==3])).cuda()
    if initial is not None:
        v0, v1 = initial
        rotator.rotation.weight.data[0] = torch.tensor(v0, dtype=torch.float32)
        rotator.rotation.weight.data[1] = torch.tensor(v1, dtype=torch.float32)
    train_rotator(rotator, X, y, n_epochs, lr)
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

    svc = LinearSVC()
    svc.fit(X, y == 3)
    v0 = svc.coef_.flatten()
    v0 = v0 / np.linalg.norm(v0)
    projections = v0 @ X.T
    remainder = X - projections.reshape(-1,1) * v0.reshape(1,-1)
    pca = PCA(n_components=1)
    pca.fit(remainder)
    v1 = pca.components_[0]
    v1 = v1 / np.linalg.norm(v1)
    print(v0.shape, v1.shape)

    # X = StandardScaler().fit_transform(X)
    rotation = train_and_extract(X, y, n_epochs=50000, lr=0.000001, initial=[v0,v1])
    X_rotated = X @ rotation

    plt.figure(figsize=(8, 6))
    plt.scatter(X_rotated[y==0, 0], X_rotated[y==0, 1], s=5, alpha=0.5, label='code (0)')
    plt.scatter(X_rotated[y==3, 0], X_rotated[y==3, 1], s=5, alpha=0.5, label='commented_code (3)')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()