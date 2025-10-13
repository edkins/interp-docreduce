import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC, LinearSVC
import torch
import plotly.graph_objects as go

from code_reload import reload_activations_np

LAYER=13
DODGY_NEURON=1038   # very large neuron that messes things up

def get_decision_directions(svm_model: SVC, X: np.ndarray, center_point: np.ndarray|None=None, epsilon:float=1e-5, return_curv: int=2, gradient_direction: np.ndarray|None=None):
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
    
    if gradient_direction is None:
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
            print("Gradient is zero; picking arbitrary direction.")
            gradient_direction = np.zeros(n_features)
            assert gradient_direction is not None
            gradient_direction[0] = 1.0

    assert gradient_direction is not None
    if not return_curv:
        return gradient_direction, [], center_point
    
    # Compute Hessian using central differences
    hessian = np.zeros((n_features, n_features))
    for i in range(n_features):
        print(i)
        js = np.arange(i, n_features)
        center_points = center_point.reshape(1, -1)
        perturbation_i = np.zeros((1, n_features))
        perturbation_i[0, i] = epsilon
        perturbation_js = np.zeros((len(js), n_features))
        perturbation_js[np.arange(len(js)), js] = epsilon
        f_pps = svm_model.decision_function(center_points + perturbation_i + perturbation_js)
        f_pms = svm_model.decision_function(center_points + perturbation_i - perturbation_js)
        f_mps = svm_model.decision_function(center_points - perturbation_i + perturbation_js)
        f_mms = svm_model.decision_function(center_points - perturbation_i - perturbation_js)
        hessian[i, js] = (f_pps - f_pms - f_mps + f_mms) / (4 * epsilon * epsilon)
        hessian[js, i] = hessian[i, js]  # Symmetry

        # for j in range(i, n_features):  # Exploit symmetry
        #     # Compute second partial derivative
        #     perturbation_i = np.zeros(n_features)
        #     perturbation_j = np.zeros(n_features)
        #     perturbation_i[i] = epsilon
        #     perturbation_j[j] = epsilon
            
        #     f_pp = svm_model.decision_function(
        #         center_point + perturbation_i + perturbation_j)[0]
        #     f_pm = svm_model.decision_function(
        #         center_point + perturbation_i - perturbation_j)[0]
        #     f_mp = svm_model.decision_function(
        #         center_point - perturbation_i + perturbation_j)[0]
        #     f_mm = svm_model.decision_function(
        #         center_point - perturbation_i - perturbation_j)[0]
            
        #     hessian[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * epsilon * epsilon)
        #     if i != j:
        #         hessian[j, i] = hessian[i, j]  # Symmetry
    
    # Find direction of maximum curvature orthogonal to gradient
    # Project Hessian onto subspace orthogonal to gradient
    # H_perp = H - (H @ g @ g.T) where g is gradient direction
    outer_product = np.outer(gradient_direction, gradient_direction)
    curvature_directions = []
    hessian_perp = hessian
    for i in range(return_curv):
        hessian_perp = hessian_perp - hessian_perp @ outer_product
        
        # Eigendecomposition to find maximum curvature direction
        eigenvalues, eigenvectors = np.linalg.eigh(hessian_perp)
        
        # Get eigenvector with largest absolute eigenvalue
        max_idx = np.argmax(np.abs(eigenvalues))
        curvature_direction = eigenvectors[:, max_idx]

        print(f"grad norm: {np.linalg.norm(gradient_direction)}, curv norm: {np.linalg.norm(curvature_direction)}, dot: {np.dot(gradient_direction, curvature_direction)}")
        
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
            print("No curvature found; picking arbitrary orthogonal direction.")
            random_vec = np.random.randn(n_features)
            curvature_direction = random_vec - np.dot(
                random_vec, gradient_direction) * gradient_direction
            curvature_direction = curvature_direction / np.linalg.norm(curvature_direction)

        curvature_directions.append(curvature_direction)
        outer_product = np.outer(curvature_direction, curvature_direction)
    
    return gradient_direction, curvature_directions, center_point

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

    print("Fitting linear SVC...")
    lsvc = LinearSVC()
    lsvc.fit(X, y == 3)
    print("Done.")
    grad_dir = lsvc.coef_.flatten()
    grad_dir = grad_dir / np.linalg.norm(grad_dir)
    print("Fitting nonlinear SVC...")
    # svc = SVC(kernel="rbf", max_iter=6000, gamma="scale", C=1)
    svc = SVC(kernel="rbf", max_iter=6000, gamma="scale", C=3)
    svc.fit(X, y == 3)
    print("Done.")
    decision_function = svc.decision_function(X)
    c = (np.abs(decision_function) <= 1 + 1e-6)

    support_vectors = X[c]
    centre_point = np.mean(support_vectors, axis=0)

    print("Getting decision directions...")
    return_curv = True
    grad_dir, [curv_dir0, curv_dir1], center_point = get_decision_directions(svc, X, center_point=centre_point, return_curv=2, epsilon=1e-4, gradient_direction=grad_dir)

    X_grad = (X - center_point.reshape(1,-1)) @ grad_dir
    X_curv0 = (X - center_point.reshape(1,-1)) @ curv_dir0
    X_curv1 = (X - center_point.reshape(1,-1)) @ curv_dir1
    marker_data = []
    classes = [("code", 0), ("commented_code", 3)]
    for clazz, i in classes:
        size = 2
        print(f"SUBSET {clazz} n={np.sum(y==i)}")
        marker_data.append(go.Scatter3d(
            x=X_grad[y==i], 
            y=X_curv0[y==i], 
            z=X_curv1[y==i], 
            marker=go.scatter3d.Marker(size=size),
            opacity=0.8, 
            mode="markers",
            name=clazz,
            legendgroup=clazz
        ))

    fig=go.Figure(data=marker_data)
    fig.show()


if __name__ == "__main__":
    main()