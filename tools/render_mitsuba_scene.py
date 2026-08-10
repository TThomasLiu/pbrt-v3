"""
Convert a Mitsuba scene to a temporary pbrt scene and render it with pbrt-v2.

Edit MITSUBA_XML below to point at a different scene, or pass a path as the
first command-line argument to override it for one run. The generated .pbrt
scene text is written to a temp directory that's discarded once the render
finishes. The rendered image keeps the template's default filename
("pbrt.exr") and is written to tools/output/, since that's the render's
working directory.

Usage:
    uv run render_mitsuba_scene.py
    uv run render_mitsuba_scene.py input/mitsuba/cbox_paraboloid.xml
"""

import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

# MITSUBA_XML = "input/mitsuba/cbox_paraboloid.xml"
# MITSUBA_XML = "../../Caustic-flow-renderer/scenes/cbox/cbox_paraboloid.xml"
MITSUBA_XML = "../../Caustic-flow-renderer/scenes/cbox/cbox_ring.xml"
# MITSUBA_XML = "../../Caustic-flow-renderer/scenes/cbox/cbox_slab.xml"
# MITSUBA_XML = "../../Caustic-flow-renderer/scenes/cbox/cbox_dotted_slab.xml"
# MITSUBA_XML = "../../Caustic-flow-renderer/scenes/cbox/cbox_mirror_sphere.xml"
# MITSUBA_XML = "../../Caustic-flow-renderer/scenes/cbox/cbox_sphere.xml"
# MITSUBA_XML = "../../Caustic-flow-renderer/scenes/cbox/cbox_flat_mirror.xml"
# MITSUBA_XML = "../../Caustic-flow-renderer/scenes/cbox/cbox_convex_slab.xml"
# MITSUBA_XML = "../../Caustic-flow-renderer/scenes/cbox/cbox_slab.xml"

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))
from mitsuba_to_scene import build_scene  # noqa: E402

PBRT_BIN = REPO_ROOT / "build" / "pbrt.exe"
if not PBRT_BIN.exists():
    PBRT_BIN = REPO_ROOT / "build" / "pbrt"

TARGET_ID = "target_obj"
INTEGRATOR_OVERRIDE = "path"
OUTPUT_DIR = TOOLS_DIR / "output"


def main() -> None:
    xml_path = Path(sys.argv[1] if len(sys.argv) > 1 else MITSUBA_XML).resolve()
    if not xml_path.exists():
        sys.exit(f"Mitsuba scene not found: {xml_path}")
    if not PBRT_BIN.exists():
        sys.exit(f"pbrt binary not found at {PBRT_BIN}; build it first.")

    print(f"Converting {xml_path}")
    root = ET.parse(xml_path).getroot()
    pbrt_text = build_scene(root, TARGET_ID, xml_path, INTEGRATOR_OVERRIDE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        scene_path = Path(tmp) / f"{xml_path.stem}.pbrt"
        scene_path.write_text(pbrt_text)
        print(f"Rendering {scene_path} with {PBRT_BIN} (output: {OUTPUT_DIR / 'pbrt.exr'})")
        subprocess.run([str(PBRT_BIN), str(scene_path)], check=True, cwd=OUTPUT_DIR)

    with open("output/temp.pbrt", "w") as f:
        f.write(pbrt_text)

    print(f"Done: {OUTPUT_DIR / 'pbrt.exr'}")


if __name__ == "__main__":
    main()
