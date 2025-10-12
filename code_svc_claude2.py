import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE, LocallyLinearEmbedding
from sklearn.decomposition import PCA
from sklearn.svm import SVC, LinearSVC
import torch

from code_reload import reload_activations_np

LAYER=13
DODGY_NEURON=1038   # very large neuron that messes things up

def get_decision_directions(svm_model: SVC, X: np.ndarray, center_point:np.ndarray|None=None, epsilon=1e-5):
    """
    Extract two orthogonal directions that characterize the local geometry
    of an SVM decision boundary.
    
    Parameters:
    -----------
    svm_model : fitted sklearn SVC
        The trained SVM classifier
    X : array-like, shape (n_samples, n_features)
        Training data (used to determine center_point if not provided)
    center_point : array-like, shape (n_features,), optional
        Point around which to compute local geometry. 
        Defaults to mean of X.
    epsilon : float
        Step size for numerical derivatives
        
    Returns:
    --------
    gradient_direction : array, shape (n_features,)
        Unit vector in direction of steepest ascent of decision function
    curvature_direction : array, shape (n_features,)
        Unit vector in direction of maximum curvature, orthogonal to gradient
    """
    n_features = X.shape[1]
    
    # Use mean of data as center point if not specified
    if center_point is None:
        center_point = np.mean(X, axis=0)
    assert center_point is not None
    
    center_point = np.atleast_2d(center_point)
    
    # Compute gradient using central differences
    gradient = np.zeros(n_features)
    for i in range(n_features):
        perturbation = np.zeros(n_features)
        perturbation[i] = epsilon
        
        point_plus = center_point + perturbation
        point_minus = center_point - perturbation
        
        f_plus = svm_model.decision_function(point_plus)[0]
        f_minus = svm_model.decision_function(point_minus)[0]
        
        gradient[i] = (f_plus - f_minus) / (2 * epsilon)
    
    # Normalize gradient to unit vector
    gradient_norm = np.linalg.norm(gradient)
    if gradient_norm > 0:
        gradient_direction = gradient / gradient_norm
    else:
        # If gradient is zero, pick arbitrary direction
        gradient_direction = np.zeros(n_features)
        gradient_direction[0] = 1.0
    
    # Compute Hessian using central differences (fully vectorized)
    # Create all perturbation combinations needed
    n_evals = (n_features * (n_features + 1)) // 2  # Upper triangle only
    eval_points = np.zeros((n_evals * 4, n_features))  # 4 evaluations per (i,j) pair
    ij_pairs = np.zeros((n_evals, 2), dtype=int)

    print(eval_points.shape, ij_pairs.shape)
    
    print("Preparing Hessian evaluations...")
    index = 0
    index2 = 0
    for i in range(n_features):
        print(i)
        for j in range(i, n_features):
            # Need 4 evaluations for each (i,j) pair
            for di in [epsilon, -epsilon]:
                for dj in [epsilon, -epsilon]:
                    eval_points[index] = center_point
                    eval_points[index,i] += di
                    eval_points[index,j] += dj
                    index += 1
                    
            ij_pairs[index2] = (i, j)
            index2 += 1

    assert index == eval_points.shape[0]
    assert index2 == ij_pairs.shape[0]
    
    # Batch evaluate all points at once
    eval_points = np.array(eval_points)
    f_vals = svm_model.decision_function(eval_points)
    
    # Reconstruct Hessian from batch results
    print("Reconstructing Hessian...")
    hessian = np.zeros((n_features, n_features))
    for idx, (i, j) in enumerate(ij_pairs):
        # Extract the 4 evaluations for this (i,j) pair
        base_idx = idx * 4
        f_pp = f_vals[base_idx]      # +epsilon, +epsilon
        f_pm = f_vals[base_idx + 1]  # +epsilon, -epsilon
        f_mp = f_vals[base_idx + 2]  # -epsilon, +epsilon
        f_mm = f_vals[base_idx + 3]  # -epsilon, -epsilon
        
        hessian[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * epsilon * epsilon)
        if i != j:
            hessian[j, i] = hessian[i, j]  # Symmetry
    
    # Find direction of maximum curvature orthogonal to gradient
    # Project Hessian onto subspace orthogonal to gradient
    # H_perp = H - (H @ g @ g.T) where g is gradient direction
    outer_product = np.outer(gradient_direction, gradient_direction)
    hessian_perp = hessian - hessian @ outer_product
    
    # Eigendecomposition to find maximum curvature direction
    eigenvalues, eigenvectors = np.linalg.eigh(hessian_perp)
    
    # Get eigenvector with largest absolute eigenvalue
    max_idx = np.argmax(np.abs(eigenvalues))
    curvature_direction = eigenvectors[:, max_idx]
    
    # Make sure it's orthogonal to gradient (should be already, but numerical errors)
    curvature_direction = curvature_direction - np.dot(
        curvature_direction, gradient_direction) * gradient_direction
    
    # Normalize
    curvature_norm = np.linalg.norm(curvature_direction)
    if curvature_norm > 0:
        curvature_direction = curvature_direction / curvature_norm
    else:
        # If no curvature found, pick arbitrary orthogonal direction
        # Use Gram-Schmidt to find orthogonal vector
        random_vec = np.random.randn(n_features)
        curvature_direction = random_vec - np.dot(
            random_vec, gradient_direction) * gradient_direction
        curvature_direction = curvature_direction / np.linalg.norm(curvature_direction)
    
    return gradient_direction, curvature_direction

@torch.no_grad()
def main():
    print("Loading...")
    X, y = reload_activations_np(4, quick_for_testing=True, place="residpa")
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
    c = (np.abs(decision_function) <= 1 + 1e-6)

    print("Getting decision directions...")
    grad_dir, curv_dir = get_decision_directions(svc, X)
    print(np.linalg.norm(grad_dir), np.linalg.norm(curv_dir), np.dot(grad_dir, curv_dir))

    X_grad = X @ grad_dir
    X_curv = X @ curv_dir

    fig, ax = plt.subplots(1, 2, figsize=(20,10), squeeze=False)
    s = 4
    ax[0,0].set_ylabel("Decision direction - gradient")
    ax[0,0].set_xlabel("Decision direction - curvature")
    # ax[0,0].hlines(0, color='gray', linestyle='dashed', alpha=0.5, xmin=-30, xmax=30)
    colors = [("red" if yv==3 else "blue") if sv else "grey" for sv,yv in zip(c,y)]
    ax[0,0].scatter(X_curv[:n_code], X_grad[:n_code], alpha=0.5, s=s, label="code", c=colors[:n_code])
    ax[0,0].scatter(X_curv[n_code:], X_grad[n_code:], alpha=0.5, s=s, label="commented_code", c=colors[n_code:])
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()