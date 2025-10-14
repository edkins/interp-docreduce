from abc import ABC, abstractmethod
from typing import Any

from vectors_now.defs import BundleSpec

class Component(ABC):
    @abstractmethod
    def dry_run_io(self, inputs: BundleSpec) -> tuple[list[str], BundleSpec]:
        ...

def lookup_component(name: str) -> Component:
    if name == "g3":
        from .source import Gemma3Source
        return Gemma3Source()
    raise ValueError(f"Unknown component {name}")