from dataclasses import dataclass
import os
from pathlib import Path
import numpy as np

import torch

Artifact = torch.Tensor | np.ndarray

@dataclass
class NamedArtifact:
    path: Path
    name: str
    data: Artifact

Bundle = dict[str, Artifact]
NamedBundle = dict[str, NamedArtifact]

def _load_artifact(p: Path, follow_refs: bool) -> NamedArtifact:
    name = p.name.removeprefix("_")
    if p.name.endswith(".ref"):
        assert follow_refs, "Cannot have a reference to a reference"
        name = name.removesuffix(".ref")
        with open(p, "r") as f:
            result = _load_artifact(Path(f.read().strip()), follow_refs=False)
            assert result.name == name, f"Reference name mismatch in {p}"
            return result
    elif p.name.endswith(".pt"):
        data = torch.load(p, map_location="cuda")
        name = name.removesuffix(".pt")
        assert isinstance(data, torch.Tensor)
        return NamedArtifact(path=p, name=name, data=data)
    elif p.name.endswith(".npy"):
        data = np.load(p)
        name = name.removesuffix(".npy")
        assert isinstance(data, np.ndarray)
        return NamedArtifact(path=p, name=name, data=data)
    else:
        raise ValueError(f"Unexpected filename: {p}")

def _list_paths(p: Path) -> list[Path]:
    if not p.is_dir():
        raise NotADirectoryError(f"{p} is not a directory")
    result = []
    with os.scandir(p) as it:
        for entry in it:
            if entry.is_file():
                assert entry.name.startswith("_")
                assert entry.name.endswith(".pt") or entry.name.endswith(".ref")
                result.append(Path(entry.path))
    return result

def _load_bundle(p: Path) -> NamedBundle:
    result = {}
    for fp in _list_paths(p):
        artifact = _load_artifact(fp, follow_refs=True)
        assert artifact.name not in result, f"Duplicate artifact name {artifact.name} in {p}"
        result[artifact.name] = artifact
    return result

def _strip_names(bundle: NamedBundle) -> Bundle:
    return {name: artifact.data for name, artifact in bundle.items()}

def _compute(input: Bundle, operation: str) -> Bundle:
    pass

def _existing_ancestor_and_steps(p: Path) -> tuple[Path, list[str]]:
    if not p.is_relative_to(ROOT):
        raise FileNotFoundError("Path must be inside ROOT")
    steps = []
    for ancestor in p.parents:
        if ancestor == ROOT or ancestor.exists():
            return ancestor, steps
        steps.append(ancestor.name)
    raise FileNotFoundError("No existing ancestor found")

def pipeline(p: Path) -> Bundle:
    ancestor, steps = _existing_ancestor_and_steps(p)