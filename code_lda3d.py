import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import matplotlib.pyplot as plt
import plotly.graph_objects as go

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
    lda = LinearDiscriminantAnalysis(n_components=3)
    X2 = lda.fit_transform(X, y)

    marker_data = []
    for i,clazz in enumerate(classes):
        size = 5 if (i == 3 and not balance) else 2
        print(f"SUBSET {clazz} n={np.sum(y==i)}")
        marker_data.append(go.Scatter3d(
            x=X2[y==i,0], 
            y=X2[y==i,1], 
            z=X2[y==i,2], 
            marker=go.scatter3d.Marker(size=2),
            opacity=0.8, 
            mode='markers',
            name=clazz,
            legendgroup=clazz
        ))

    fig=go.Figure(data=marker_data)
    fig.show()

if __name__ == "__main__":
    main()