"""
Convert a Wavefront OBJ file into a pbrt scene by:
  1. Running the repo's obj2pbrt tool to convert the OBJ into a pbrt fragment.
  2. Extracting the "Shape \"trianglemesh\" ... ]" block(s) from that fragment
     (ignoring obj2pbrt's own Material/Texture lines).
  3. Splicing the triangle mesh directly into tools/cornell_box_template.pbrt,
     in place of its "Test object" Include line.

Usage:
    uv run obj_to_scene.py input/bunny.obj
    uv run obj_to_scene.py input/bunny.obj --output output/bunny_scene.pbrt
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
OBJ2PBRT = REPO_ROOT / "build" / "obj2pbrt.exe"
if not OBJ2PBRT.exists():
    OBJ2PBRT = REPO_ROOT / "build" / "obj2pbrt"
TEMPLATE_SCENE = TOOLS_DIR / "cornell_box_template.pbrt"

INCLUDE_RE = re.compile(r'^\s*Include\s+"[^"]*"\s*$', re.MULTILINE)
TRIANGLEMESH_RE = re.compile(
    r'Shape\s+"trianglemesh".*?(?=\s*AttributeEnd)', re.DOTALL
)


def run_obj2pbrt(obj_path: Path) -> str:
    if not OBJ2PBRT.exists():
        sys.exit(f"obj2pbrt binary not found at {OBJ2PBRT}; build it first.")
    with tempfile.TemporaryDirectory() as tmp:
        fragment_path = Path(tmp) / "fragment.pbrt"
        subprocess.run(
            [str(OBJ2PBRT), str(obj_path), str(fragment_path)],
            check=True,
        )
        return fragment_path.read_text()


def extract_trianglemeshes(fragment: str) -> str:
    meshes = TRIANGLEMESH_RE.findall(fragment)
    if not meshes:
        sys.exit("No \"Shape \\\"trianglemesh\\\"\" block found in obj2pbrt output")
    return "\n".join(meshes)


def build_scene(trianglemesh_block: str, scene_out: Path) -> None:
    template = TEMPLATE_SCENE.read_text()
    new_scene, count = INCLUDE_RE.subn(trianglemesh_block, template, count=1)
    if count == 0:
        sys.exit(f"Could not find an Include line to replace in {TEMPLATE_SCENE}")
    scene_out.parent.mkdir(parents=True, exist_ok=True)
    scene_out.write_text(new_scene)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("obj_file", type=Path, help="Path to the input .obj file")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for the generated scene .pbrt file (default: tools/output/<obj name>_scene.pbrt)",
    )
    args = parser.parse_args()

    obj_path = args.obj_file.resolve()
    if not obj_path.exists():
        sys.exit(f"OBJ file not found: {obj_path}")

    stem = obj_path.stem
    scene_out = (args.output or (TOOLS_DIR / "output" / f"{stem}_scene.pbrt")).resolve()

    def rel(path: Path) -> str:
        try:
            return str(path.relative_to(TOOLS_DIR))
        except ValueError:
            return str(path)

    print(f"Converting {rel(obj_path)} with obj2pbrt")
    fragment = run_obj2pbrt(obj_path)

    print("Extracting trianglemesh geometry")
    trianglemesh_block = extract_trianglemeshes(fragment)

    print(f"Building scene {rel(scene_out)} from template {rel(TEMPLATE_SCENE)}")
    build_scene(trianglemesh_block, scene_out)

    print(f"Done: {rel(scene_out)}")


if __name__ == "__main__":
    main()
