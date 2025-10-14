
from pathlib import Path
from typing import Literal


ArtifactSpec = Literal["pt","npy"]
ArtifactPath = Path | ArtifactSpec
BundleSpec = dict[str, ArtifactSpec]
BundlePaths = dict[str, Path]

ROOT = Path("pipelines")
