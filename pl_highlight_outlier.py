import argparse
from sklearn.decomposition import PCA
import torch
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from pseudo_linear import PseudoLinearGemma3

# Interesting tokens in documents/stackoverflow.txt:
# 381
# 519
# 769

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("--layer", type=int, default=10, help="Layer number to analyze")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)

    gate = pseudo.gate[2:-2,:,:].permute(1,0,2).reshape(pseudo.n_tokens, -1)
    # iso_forest = IsolationForest(contamination=0.1, random_state=0)
    # outliers = iso_forest.fit_predict(gate.numpy())
    reduced = PCA(n_components=100).fit_transform(gate.numpy())
    lof = LocalOutlierFactor(contamination=0.03)
    outliers = lof.fit_predict(reduced)

    for i, token in enumerate(pseudo.token_strings):
        if outliers[i] == -1:
            if token == "\n":
                print(f"\33[37;41m⏎\33[m\n", end="")
            else:
                print(f"\33[37;41m{token}\33[m", end="")
        else:
            print(token, end="")
    print()

if __name__ == "__main__":
    main()