import argparse
import matplotlib
from sklearn.decomposition import PCA
import transformers
import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import mplcursors
import umap

@torch.no_grad()
def main():
    # matplotlib.use("qtagg")
    parser = argparse.ArgumentParser(description="Process some documents.")
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("--together", action="store_true", help="Whether to display all layers together")
    parser.add_argument("--umap", action="store_true", help="Use UMAP instead of t-SNE")
    parser.add_argument("--pca", action="store_true", help="Use PCA instead of t-SNE")
    parser.add_argument("--3d", action="store_true", help="3D visualization")
    args = parser.parse_args()

    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto"
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "google/gemma-3-1b-pt",
    )
    
    with open(args.input_file, 'r') as file:
        document = file.read()

    d_model = 1152
    n_tokens = 300
    n_layers = 27

    document_tokens = torch.tensor([tokenizer(document)[0].ids[:n_tokens]], dtype=torch.int32, device=model.device)
    stuff = model(input_ids=document_tokens, use_cache=False, output_hidden_states=True).hidden_states
    assert len(stuff) == n_layers, f"Unexpected number of layers: {len(stuff)}"

    model = None

    X = np.zeros((n_layers * n_tokens, d_model), dtype=np.float32)
    layernum = np.zeros((n_layers * n_tokens,), dtype=np.int32)
    for layer, item in enumerate(stuff):
        assert item.shape == (1, n_tokens, d_model), f"Unexpected shape: {item.shape}"
        pos = layer * n_tokens
        X[pos:pos + n_tokens, :] = item[0].to(torch.float32).cpu().numpy()
        layernum[pos:pos + n_tokens] = layer

    stuff = None
    three_d = args.__dict__["3d"]
    if three_d:
        n_components = 3
    else:
        n_components = 2
    if args.pca:
        reducer = PCA(n_components=n_components)
    elif args.umap:
        reducer = umap.UMAP(n_components=n_components, verbose=True)
    else:
        reducer = TSNE(n_components=n_components, verbose=2)
    # reducer = PCA(n_components=2)
    X_embedded = reducer.fit_transform(X)
    artists = []

    if args.together:
        if three_d:
            ax = plt.figure(figsize=(8, 8)).add_subplot(projection='3d')
            artists.append(ax.scatter(X_embedded[:, 0], X_embedded[:, 1], X_embedded[:, 2], c=layernum, s=1, cmap='viridis'))
        else:
            fig, ax = plt.subplots(1, 1, figsize=(8, 8), squeeze=False)
            artists.append(ax[0, 0].scatter(X_embedded[:, 0], X_embedded[:, 1], c=layernum, s=1, cmap='viridis'))
            ax[0, 0].set_title("All layers")
            ax[0, 0].set_xticks([])
            ax[0, 0].set_yticks([])
    else:
        fig, ax = plt.subplots(5, 6, figsize=(15, 12))
        minx = np.min(X_embedded[:, 0])
        maxx = np.max(X_embedded[:, 0])
        miny = np.min(X_embedded[:, 1])
        maxy = np.max(X_embedded[:, 1])
        for i in range(30):
            pos = i * n_tokens
            r, c = divmod(i, 6)
            ax[r, c].set_title(f"Layer {i}")
            if i < n_layers:
                artists.append(ax[r, c].scatter(X_embedded[pos:pos + n_tokens, 0], X_embedded[pos:pos + n_tokens, 1], s=1))
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            ax[r, c].set_xlim(minx, maxx)
            ax[r, c].set_ylim(miny, maxy)
    plt.tight_layout()

    if not three_d:
        def get_token(index: int) -> str:
            index %= n_tokens
            index0 = max(0, index - 1)
            index1 = min(n_tokens - 1, index + 1)
            return tokenizer.decode(document_tokens[0, index0:index1+1])

        mplcursors.cursor(artists, hover=True).connect("add", lambda sel: sel.annotation.set_text(
            get_token(sel.index)
        ))
    plt.show()

if __name__ == "__main__":
    main()
