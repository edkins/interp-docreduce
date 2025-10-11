import argparse
import numpy as np
from sklearn.decomposition import PCA
import torch
from sklearn.cluster import BisectingKMeans, KMeans
from matplotlib import pyplot as plt
import mplcursors
from sklearn.manifold import TSNE
from umap import UMAP

from pseudo_linear import PseudoLinearGemma3

def get_components(pseudo: PseudoLinearGemma3, layer_min: int, layer_max: int, components: list[str]) -> torch.Tensor:
    results = []
    for component in components:
        results.append(getattr(pseudo, component)[layer_min:layer_max,:,:].permute(1,0,2).reshape(pseudo.n_tokens, -1))
    return torch.concat(results, dim=1)

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("--separate", action="store_true", help="Show layers separately")
    parser.add_argument("--components", "-c", nargs="+", choices=["resid","post_attn_resid","gate","up","down","activated"], help="Which components to use for clustering")
    parser.add_argument("--kmeans", action="store_true", help="Use KMeans instead of BisectingKMeans")
    parser.add_argument("--tsne", action="store_true", help="Show t-SNE plot")
    parser.add_argument("--umap", action="store_true", help="Show UMAP plot")
    parser.add_argument("--pca", action="store_true", help="Show PCA plot")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)
    colors = ["31;1", "31", "33", "33;1", "32;1", "32",
              "36", "36;1", "37;1", "37", "35", "35;1", "34;1", "34"]
    plot_colors = ["red", "darkred", "orange", "brown", "green", "darkgreen",
                   "cyan", "darkcyan", "lightgray", "gray", "purple", "darkviolet", "blue", "darkblue"]
    
    n_displays = pseudo.n_layers if args.separate else 1
    gate = None
    clusters = None
    for layer in range(n_displays):
        if args.separate:
            print(f"\33[m===== Layer {layer} =====")
            gate = get_components(pseudo, layer, layer+1, args.components)
        else:
            gate = get_components(pseudo, 2, 24, args.components)
        if args.kmeans:
            clusterer = KMeans(n_clusters=14, random_state=0)
        else:
            clusterer = BisectingKMeans(n_clusters=14, random_state=0)
        clusters = clusterer.fit_predict(gate.numpy())
        
        # for i in range(100):
        #     print(f"Cluster {i}: ", end="")
        #     # find parent
        #     for j, (left, right) in enumerate(agglom.children_):
        #         if clusters[left] == i or clusters[right] == i:
        #             parent = max(clusters[left], clusters[right])
        #             print(f"parent {parent}", end=" ")
        #             break

        prev_cluster = None
        for i, token in enumerate(pseudo.token_strings):
            cluster = clusters[i].item()
            if cluster != prev_cluster:
                print(f"\33[0;{colors[cluster]}m", end="")
                prev_cluster = cluster
            print(token.replace("\n", "⏎\n"), end="")
        print("\33[m")

    if (args.tsne or args.umap or args.pca) and not args.separate:
        assert gate is not None and clusters is not None
        token_strings = pseudo.token_strings
        pseudo = None  # free memory
        tsne = TSNE(n_components=2, verbose=2)
        if gate.shape[1] > 2000 and args.tsne:
            gate_pca = PCA(n_components=min(gate.shape[0], 2000)).fit_transform(gate.numpy())
            gate_2d = tsne.fit_transform(gate_pca)
        elif args.tsne:
            gate_2d = tsne.fit_transform(gate.numpy())
        elif args.umap:
            umap = UMAP(n_components=2, verbose=True)
            gate_2d = umap.fit_transform(gate.numpy())
        elif args.pca:
            pca = PCA(n_components=2)
            gate_2d = pca.fit_transform(gate.numpy())
        plt.figure(figsize=(10,10))
        d = {}
        for i in range(14):
            points = gate_2d[clusters == i]  # type: ignore
            artist = plt.scatter(points[:,0], points[:,1], label=f"Cluster {i}", color=plot_colors[i])
            d[artist] = np.where(clusters == i)[0]

        cursor = mplcursors.cursor(hover=True)
        @cursor.connect("add")
        def on_add(sel):
            artist = sel.artist
            index = sel.index
            token = token_strings[d[artist][index]]
            sel.annotation.set(text=repr(token))
            # sel.annotation.get_bbox_patch().set(fc=plot_colors[cluster], alpha=0.8)

        plt.show()


if __name__ == "__main__":
    main()