from vectors_now.components import Component
from vectors_now.defs import BundleSpec


class Gemma3Source(Component):
    def dry_run_io(self, inputs: BundleSpec) -> tuple[list[str], BundleSpec]:
        raise NotImplementedError("Gemma3Source is not implemented yet")