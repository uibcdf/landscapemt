"""Shared GROMACS inputs for noninteracting particles in BenchLab."""

import subprocess
from string import ascii_uppercase

TOPOLOGY = """[ defaults ]
1 2 no
[ atomtypes ]
X 12.0 0.0 A 0.3 0.0
[ moleculetype ]
Point 1
[ atoms ]
1 X 1 REF X 1 0.0 12.0
[ system ]
BenchLab points
[ molecules ]
Point {count}
"""
PULL = """pull = yes
pull-ngroups = 2
pull-ncoords = 1
pull-group1-name = A
pull-group2-name = B
pull-coord1-type = umbrella
pull-coord1-geometry = distance
pull-coord1-groups = 1 2
pull-coord1-dim = {axes}
pull-coord1-init = {center:.12g}
pull-coord1-k = {spring:.12g}
"""


def write_points(folder, count):
    """Give each point its own group and keep the entire system in group 0."""
    (folder / "topol.top").write_text(TOPOLOGY.format(count=count))
    indices = range(1, count + 1)
    system = " ".join(map(str, indices))
    groups = "".join(
        f"[ {name} ]\n{i}\n"
        for i, name in zip(indices, ascii_uppercase[:count], strict=True)
    )
    (folder / "index.ndx").write_text(f"[ System ]\n{system}\n{groups}")


def invoke(executable, folder, *args, stdin=None):
    proc = subprocess.run(
        [executable, *args],
        cwd=folder,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode:
        raise RuntimeError(
            f"{args[0]} failed\n{proc.stdout[-500:]}\n{proc.stderr[-1500:]}"
        )
    return proc.stdout
