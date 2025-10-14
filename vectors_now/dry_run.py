from dataclasses import dataclass
from pathlib import Path

from vectors_now.components import Component, lookup_component
from vectors_now.defs import ROOT, BundlePaths, BundleSpec

@dataclass
class ScheduleStep:
    inputs: list[Path]
    outputs: list[Path]
    component: Component

Schedule = list[ScheduleStep]

def print_schedule(s: Schedule) -> None:
    for i,step in enumerate(s):
        print(f"Step {i}:")
        print(f"  Component: {step.component.__class__.__name__}")
        print(f"  Inputs:")
        for inp in step.inputs:
            print(f"    {inp}")
        print(f"  Outputs:")
        for out in step.outputs:
            print(f"    {out}")

def dry_run_pipeline(p: Path) -> Schedule:
    assert p.is_relative_to(Path("pipelines")), f"{p} is not under pipelines/"
    result: Schedule = []
    current_paths: BundlePaths = {}
    current_types: BundleSpec = {}
    for parent in list(reversed(p.parents)) + [p]:
        if parent == Path(".") or parent == ROOT:
            continue
        
        result_types: BundleSpec = {}
        names = list(parent.name.split("."))
        for i,name in enumerate(names):
            component = lookup_component(name)
            inputs, outputs = component.dry_run_io(current_types)

            names_so_far = ".".join(names[:i+1])
            result.append(ScheduleStep(
                inputs=[current_paths[iname] for iname in inputs],
                outputs=[parent.parent / f"{names_so_far}._{oname}.mem" for oname in outputs.keys()],
                component=component
            ))
            for oname, otype in outputs.items():
                current_paths[oname] = parent.parent / f"{names_so_far}._{oname}.mem"
                result_types[oname] = otype
                current_types[oname] = otype
        
        # caching stage
        if parent != p:
            continue
        for oname in list(current_paths.keys()):
            opath = current_paths[oname]
            if not opath.name.endswith(".mem"):
                continue
            fs_path = parent / f"_{oname}.{current_types[oname]}"
            current_paths[oname] = fs_path
            for step in result:
                step.outputs = [fs_path if o == opath else o for o in step.outputs]

    return result