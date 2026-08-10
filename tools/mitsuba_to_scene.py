"""
Convert a Mitsuba scene (e.g. input/mitsuba/cbox_paraboloid.xml) into a pbrt
scene that uses photon mapping, by:
  1. Parsing the XML directly (xml.etree) for everything that can be copied
     literally: the sensor's <lookat origin target up> (-> pbrt LookAt), the
     light's type/intensity/radiance, the target object's BSDF
     (conductor/none -> mirror, or dielectric -> glass), and its
     <transform name="to_world"> stack.
  2. Converting the target object's shape:
       - type="obj": through obj2pbrt, the same way obj_to_scene.py does.
       - type="sphere"/"disk"/"cylinder": mapped directly onto pbrt's
         native equivalent Shape (see build_primitive_shape_lines), no mesh
         conversion needed.
       - type="rectangle": emitted directly as a 2-triangle mesh (pbrt has
         no native rectangle primitive).
     Either way, the resulting Shape statement(s) are prefixed with pbrt
     Scale/Rotate/Translate commands copied from the Mitsuba transform stack
     in *reverse* order: Mitsuba applies a transform stack to a point in
     listed order (first child first), while pbrt's CTM composition applies
     the *last*-issued command to the point first, so matching the final
     transform requires reversing the list (see parse_transform_ops for the
     full derivation).
  3. Loading the scene through the `mitsuba` module only when there's an area
     light, to resolve its rectangle shape's to_world and bake the quad's
     corners into world space (this is the one place a literal command copy
     doesn't work as cleanly, since we want baked corner points, not a
     transform stack, for a light shape).
  4. Splicing the resulting camera/light/object blocks into
     tools/cornell_box_template.pbrt, which already carries the photon
     mapping SurfaceIntegrator settings.

Assumptions (per the fixed scene convention this tool targets):
  - Exactly one light: either a shapeless <emitter type="point"> or a
    <shape type="rectangle"> with a nested <emitter type="area">.
  - Exactly one target object: a <shape id="target_obj"> (override with
    --target-id), type "obj", "sphere", "disk", "cylinder" (only without
    explicit p0/p1), or "rectangle", whose BSDF is either
    conductor/material=none (delta mirror) or dielectric (glass).

Usage:
    uv run mitsuba_to_scene.py input/mitsuba/cbox_paraboloid.xml
    uv run mitsuba_to_scene.py input/mitsuba/cbox_paraboloid.xml --output output/cbox_paraboloid_scene.pbrt
"""

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
from obj_to_scene import run_obj2pbrt, extract_trianglemeshes  # noqa: E402

TEMPLATE_SCENE = TOOLS_DIR / "cornell_box_template.pbrt"

LOOKAT_RE = re.compile(r"^LookAt .*$", re.MULTILINE)
LIGHT_BLOCK_RE = re.compile(
    r"# ---- Area Light \(ceiling light\) ----\nAttributeBegin\n.*?\nAttributeEnd",
    re.DOTALL,
)
TEST_OBJECT_BLOCK_RE = re.compile(
    r"# ---- Test object ----\nAttributeBegin\n.*?\nAttributeEnd", re.DOTALL
)


# ---------------------------------------------------------------------------
# XML helpers (scalar properties only -- no transform math here)
# ---------------------------------------------------------------------------


def parse_rgb_or_float(elem: ET.Element) -> tuple[float, float, float]:
    value = elem.attrib["value"]
    parts = [p.strip() for p in value.split(",")]
    if len(parts) == 1:
        v = float(parts[0])
        return (v, v, v)
    if len(parts) == 3:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    sys.exit(f"Cannot parse rgb/float value {value!r}")


def find_named_child(elem: ET.Element, tag: str, name: str) -> ET.Element | None:
    for child in elem:
        if child.tag == tag and child.attrib.get("name") == name:
            return child
    return None


def _xyz(elem: ET.Element, default: float) -> tuple[float, float, float]:
    return (
        float(elem.attrib.get("x", default)),
        float(elem.attrib.get("y", default)),
        float(elem.attrib.get("z", default)),
    )


def parse_transform_ops(shape_elem: ET.Element) -> list[str]:
    """Copy a target_obj's <transform name="to_world"> stack into pbrt
    Transform commands, in *reverse* of the XML order.

    Mitsuba applies a <transform> stack to a point in the order listed --
    first child transforms the point first, i.e. p' = last(...(first(p))).
    pbrt instead composes its CTM as CTM = cmd1 . cmd2 . cmd3 (each new
    Transform statement right-multiplies), so applied to a point that's
    p' = cmd1(cmd2(cmd3(p))) -- the *last*-issued pbrt command is the one
    applied to the point first. So to reproduce the same final transform,
    the pbrt commands must be listed in the opposite order from the Mitsuba
    XML (e.g. Mitsuba's scale, rotate, translate becomes pbrt's Translate,
    Rotate, Scale).
    """
    transform_elem = shape_elem.find("transform")
    if transform_elem is None:
        return []
    ops = []
    for child in transform_elem:
        if child.tag == "translate":
            x, y, z = _xyz(child, default=0.0)
            ops.append(f"Translate {fmt(x)} {fmt(y)} {fmt(z)}")
        elif child.tag == "scale":
            if "value" in child.attrib:
                v = float(child.attrib["value"])
                x = y = z = v
            else:
                x, y, z = _xyz(child, default=1.0)
            ops.append(f"Scale {fmt(x)} {fmt(y)} {fmt(z)}")
        elif child.tag == "rotate":
            x, y, z = _xyz(child, default=0.0)
            angle = float(child.attrib.get("angle", 0.0))
            ops.append(f"Rotate {fmt(angle)} {fmt(x)} {fmt(y)} {fmt(z)}")
        else:
            sys.exit(
                f"Unsupported transform op <{child.tag}> in target_obj to_world "
                "(expected translate/scale/rotate)"
            )
    ops.reverse()
    return ops


def _parse_vec3(value: str) -> tuple[float, float, float]:
    parts = [float(p) for p in value.split(",")]
    if len(parts) != 3:
        sys.exit(f"Expected 3 comma-separated components, got {value!r}")
    return (parts[0], parts[1], parts[2])


def parse_camera_lookat(root: ET.Element) -> tuple[tuple, tuple, tuple]:
    """Copy the sensor's <lookat origin target up> straight from the XML
    instead of re-deriving it from mitsuba's orthogonalized to_world matrix
    -- that reconstruction is a mathematically equivalent camera transform,
    but produces different (Gram-Schmidt'd) numbers than the original inputs,
    which is confusing to read and not what a "converted" scene should look
    like.
    """
    for sensor in root.iter("sensor"):
        transform_elem = sensor.find("transform")
        if transform_elem is None:
            continue
        lookat = transform_elem.find("lookat")
        if lookat is None:
            continue
        origin = _parse_vec3(lookat.attrib["origin"])
        target = _parse_vec3(lookat.attrib["target"])
        up = _parse_vec3(lookat.attrib["up"])
        return origin, target, up
    sys.exit('No <sensor><transform name="to_world"><lookat .../></transform></sensor> found')


def target_obj_filename(shape_elem: ET.Element, xml_path: Path) -> Path:
    filename_elem = find_named_child(shape_elem, "string", "filename")
    if filename_elem is None:
        sys.exit(f'Shape "{shape_elem.attrib.get("id")}" has no <string name="filename">')
    return (xml_path.parent / filename_elem.attrib["value"]).resolve()


def build_primitive_shape_lines(shape_elem: ET.Element) -> tuple[list[str], list[str]]:
    """Map a target_obj expressed as one of Mitsuba's built-in analytic
    shapes (sphere/disk/cylinder) onto pbrt's equivalent native Shape,
    instead of requiring an .obj mesh.

    Returns (extra_transform_ops, shape_lines): extra_transform_ops are
    additional pbrt Transform commands to fold into the target_obj's
    <transform name="to_world"> stack (for Mitsuba's center/radius
    shortcuts, which are just sugar for an implicit innermost translate),
    and shape_lines is the pbrt "Shape ..." statement(s).
    """
    kind = shape_elem.attrib.get("type")

    if kind == "sphere":
        radius_elem = find_named_child(shape_elem, "float", "radius")
        radius = float(radius_elem.attrib["value"]) if radius_elem is not None else 1.0
        center_elem = find_named_child(shape_elem, "point", "center")
        extra_ops = []
        if center_elem is not None:
            cx, cy, cz = _parse_vec3(center_elem.attrib["value"])
            if (cx, cy, cz) != (0.0, 0.0, 0.0):
                # Mitsuba's center/radius shortcut is equivalent to an
                # implicit translate applied *before* any explicit
                # to_world -- i.e. the innermost transform. parse_transform_ops
                # already returns its ops in pbrt order (last-issued applied
                # first), so appending this at the end makes it the
                # innermost/last-applied-first command, matching that.
                extra_ops.append(f"Translate {fmt(cx)} {fmt(cy)} {fmt(cz)}")
        return extra_ops, [f'Shape "sphere" "float radius" [{fmt(radius)}]']

    if kind == "disk":
        # Mitsuba's disk is the unit disk (radius 1) in the local z=0 plane
        # by default, positioned/scaled entirely via to_world -- same as
        # pbrt's disk defaults (radius 1, height 0), so no shape parameters
        # are needed here.
        return [], ['Shape "disk"']

    if kind == "cylinder":
        if find_named_child(shape_elem, "point", "p0") is not None or \
           find_named_child(shape_elem, "point", "p1") is not None:
            sys.exit(
                'target_obj cylinder with explicit p0/p1 endpoints is not '
                'supported (would require deriving an axis-aligning rotation); '
                'position it with a <transform name="to_world"> instead, using '
                'Mitsuba\'s default axis from (0,0,0) to (0,0,1)'
            )
        radius_elem = find_named_child(shape_elem, "float", "radius")
        radius = float(radius_elem.attrib["value"]) if radius_elem is not None else 1.0
        # Mitsuba's default cylinder spans z in [0, 1]; pbrt's default is
        # [-1, 1], so zmin/zmax must be given explicitly to match.
        return [], [
            f'Shape "cylinder" "float radius" [{fmt(radius)}] '
            '"float zmin" [0] "float zmax" [1]'
        ]

    if kind == "rectangle":
        # Mitsuba's rectangle is the unit square (x,y in [-1,1], z=0) in
        # local space -- the same canonical quad build_light_block uses for
        # the area light. pbrt has no native rectangle primitive though, so
        # emit it directly as a 2-triangle mesh, positioned entirely via the
        # transform command stack (same as sphere/disk/cylinder above -- no
        # obj2pbrt or mitsuba module needed).
        return [], [
            'Shape "trianglemesh"',
            '"point P" [ -1 -1 0   1 -1 0   1 1 0   -1 1 0 ]',
            '"integer indices" [ 0 1 2   2 3 0 ]',
        ]

    sys.exit(
        f'Unsupported target_obj shape type {kind!r} '
        '(expected "obj", "sphere", "disk", "cylinder", or "rectangle")'
    )


def find_shape_elem(root: ET.Element, shape_id: str) -> ET.Element:
    for shape in root.iter("shape"):
        if shape.attrib.get("id") == shape_id:
            return shape
    sys.exit(f"No <shape id=\"{shape_id}\"> found in scene")


def resolve_bsdf_elem(root: ET.Element, shape_elem: ET.Element) -> ET.Element:
    bsdf = shape_elem.find("bsdf")
    if bsdf is not None:
        return bsdf
    ref = shape_elem.find("ref")
    if ref is not None:
        ref_id = ref.attrib["id"]
        for bsdf in root.iter("bsdf"):
            if bsdf.attrib.get("id") == ref_id:
                return bsdf
        sys.exit(f"<ref id=\"{ref_id}\"> did not resolve to a top-level <bsdf>")
    sys.exit(f"Shape \"{shape_elem.attrib.get('id')}\" has neither <bsdf> nor <ref>")


def target_material_line(root: ET.Element, shape_elem: ET.Element) -> str:
    bsdf = resolve_bsdf_elem(root, shape_elem)
    kind = bsdf.attrib.get("type")
    if kind == "conductor":
        material = find_named_child(bsdf, "string", "material")
        if material is not None and material.attrib.get("value") != "none":
            sys.exit(
                f"Only conductor material=\"none\" is supported, got "
                f"{material.attrib.get('value')!r}"
            )
        return 'Material "mirror" "color Kr" [1.0 1.0 1.0]'
    if kind == "dielectric":
        int_ior = find_named_child(bsdf, "float", "int_ior")
        ext_ior = find_named_child(bsdf, "float", "ext_ior")
        index = 1.5
        if int_ior is not None and ext_ior is not None:
            index = float(int_ior.attrib["value"]) / float(ext_ior.attrib["value"])
        elif int_ior is not None:
            index = float(int_ior.attrib["value"])
        return f'Material "glass" "float index" [{index:.6g}]'
    sys.exit(f'Unsupported target_obj BSDF type {kind!r} (expected conductor or dielectric)')


def find_optional_child(elem: ET.Element, names: list[tuple[str, str]]) -> ET.Element | None:
    """Like find_named_child, but tries several (tag, name) pairs in order.

    Written as an explicit loop (rather than `find_named_child(...) or
    find_named_child(...)`) because an ET.Element with no sub-elements --
    which is exactly what a leaf element like <rgb name="intensity"
    value="1.0"/> is -- is falsy, so `or` would skip right past a real,
    found element and silently fall through to the next lookup.
    """
    for tag, name in names:
        found = find_named_child(elem, tag, name)
        if found is not None:
            return found
    return None


def find_light(root: ET.Element) -> dict:
    for emitter in root:
        if emitter.tag == "emitter" and emitter.attrib.get("type") == "point":
            position_elem = find_named_child(emitter, "point", "position")
            intensity_elem = find_optional_child(
                emitter, [("rgb", "intensity"), ("float", "intensity")]
            )
            position = tuple(
                float(p) for p in position_elem.attrib["value"].split(",")
            )
            intensity = (
                parse_rgb_or_float(intensity_elem) if intensity_elem is not None else (1, 1, 1)
            )
            return {"kind": "point", "position": position, "intensity": intensity}

    for shape in root.iter("shape"):
        emitter = shape.find("emitter")
        if emitter is not None and emitter.attrib.get("type") == "area":
            radiance_elem = find_optional_child(
                emitter, [("rgb", "radiance"), ("float", "radiance")]
            )
            radiance = parse_rgb_or_float(radiance_elem) if radiance_elem is not None else (1, 1, 1)
            nsamples_elem = find_named_child(emitter, "integer", "nsamples")
            nsamples = int(nsamples_elem.attrib["value"]) if nsamples_elem is not None else 20
            shape_id = shape.attrib.get("id")
            if shape_id is None:
                sys.exit("Area light <shape> needs an id= so it can be looked up in mitsuba")
            return {
                "kind": "area",
                "radiance": radiance,
                "nsamples": nsamples,
                "shape_id": shape_id,
            }

    sys.exit("No <emitter type=\"point\"> or shape-attached <emitter type=\"area\"> found")


# ---------------------------------------------------------------------------
# mitsuba helpers -- only for the area light's rectangle shape, where we need
# real to_world matrix math rather than a literal transform command copy
# (the camera and the target object's transforms are instead copied verbatim
# by parse_camera_lookat / parse_transform_ops above). Loaded lazily, only
# when the scene actually has an area light, so a point-light scene doesn't
# need a working mitsuba install at all.
# ---------------------------------------------------------------------------


def load_mitsuba_scene(xml_path: Path, overrides: dict[str, str]):
    try:
        import mitsuba as mi
    except ImportError:
        sys.exit(
            "The `mitsuba` package is required to resolve the area light's "
            "transform. Install it with `uv sync` in tools/ (see tools/pyproject.toml)."
        )
    mi.set_variant("scalar_rgb")
    return mi.load_file(str(xml_path), **overrides)


def find_mitsuba_shape(scene, shape_id: str):
    for shape in scene.shapes():
        if shape.id() == shape_id:
            return shape
    sys.exit(f"mitsuba scene has no shape with id \"{shape_id}\" (check --target-id)")


def get_world_space_quad(scene, shape_id: str):
    import mitsuba as mi

    shape = find_mitsuba_shape(scene, shape_id)
    to_world = mi.traverse(shape)["to_world"]
    corners_local = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
    corners_world = []
    for x, y, z in corners_local:
        p = to_world @ mi.Point3f(x, y, z)
        corners_world.append((float(p.x), float(p.y), float(p.z)))
    return corners_world


# ---------------------------------------------------------------------------
# pbrt text generation
# ---------------------------------------------------------------------------


def fmt(v: float) -> str:
    return f"{v:.6g}"


def build_lookat_line(eye, look, up) -> str:
    coords = " ".join(fmt(v) for v in (*eye, *look, *up))
    return f"LookAt {coords}"


def build_light_block(light: dict, xml_path: Path, integrator_override: str) -> str:
    if light["kind"] == "point":
        px, py, pz = light["position"]
        ir, ig, ib = light["intensity"]
        return (
            "# ---- Point Light ----\n"
            "AttributeBegin\n"
            f"\tTranslate {fmt(px)} {fmt(py)} {fmt(pz)}\n"
            f'\tLightSource "point" "rgb I" [ {fmt(ir)} {fmt(ig)} {fmt(ib)} ]\n'
            "AttributeEnd"
        )

    lr, lg, lb = light["radiance"]
    scene = load_mitsuba_scene(xml_path, {"integrator": integrator_override})
    corners = get_world_space_quad(scene, light["shape_id"])
    points = "   ".join(f"{fmt(x)} {fmt(y)} {fmt(z)}" for x, y, z in corners)
    return (
        "# ---- Area Light ----\n"
        "AttributeBegin\n"
        f'\tAreaLightSource "area" "color L" [ {fmt(lr)} {fmt(lg)} {fmt(lb)} ] '
        f'"integer nsamples" [{light["nsamples"]}]\n'
        '\tShape "trianglemesh"\n'
        f'\t\t"point P" [ {points} ]\n'
        '\t\t"integer indices" [ 0 1 2   2 3 0 ]\n'
        "AttributeEnd"
    )


def build_target_object_block(root: ET.Element, shape_elem: ET.Element, xml_path: Path) -> str:
    material_line = target_material_line(root, shape_elem)
    transform_ops = parse_transform_ops(shape_elem)

    if shape_elem.attrib.get("type") == "obj":
        obj_path = target_obj_filename(shape_elem, xml_path)
        if not obj_path.exists():
            sys.exit(f"target_obj mesh file not found: {obj_path}")
        fragment = run_obj2pbrt(obj_path)
        shape_block = extract_trianglemeshes(fragment)
    else:
        extra_ops, shape_lines = build_primitive_shape_lines(shape_elem)
        transform_ops = transform_ops + extra_ops
        shape_block = "\n".join(f"\t{line}" for line in shape_lines)

    lines = ["# ---- Target object ----", "AttributeBegin"]
    lines.extend(f"\t{op}" for op in transform_ops)
    lines.append(f"\t{material_line}")
    lines.append(shape_block)
    lines.append("AttributeEnd")
    return "\n".join(lines)


def build_scene(root: ET.Element, shape_id: str, xml_path: Path, integrator_override: str) -> str:
    template = TEMPLATE_SCENE.read_text()

    eye, look, up = parse_camera_lookat(root)
    template, count = LOOKAT_RE.subn(build_lookat_line(eye, look, up), template, count=1)
    if count == 0:
        sys.exit(f"Could not find a LookAt line in {TEMPLATE_SCENE}")

    light = find_light(root)
    light_block = build_light_block(light, xml_path, integrator_override)
    template, count = LIGHT_BLOCK_RE.subn(lambda m: light_block, template, count=1)
    if count == 0:
        sys.exit(f"Could not find the Area Light block in {TEMPLATE_SCENE}")

    shape_elem = find_shape_elem(root, shape_id)
    target_block = build_target_object_block(root, shape_elem, xml_path)
    template, count = TEST_OBJECT_BLOCK_RE.subn(lambda m: target_block, template, count=1)
    if count == 0:
        sys.exit(f"Could not find the Test object block in {TEMPLATE_SCENE}")

    return template


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml_file", type=Path, help="Path to the input Mitsuba .xml scene")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for the generated scene .pbrt file (default: tools/output/<xml name>_scene.pbrt)",
    )
    parser.add_argument(
        "--target-id",
        default="target_obj",
        help='id= of the target <shape> to convert (default: "target_obj")',
    )
    parser.add_argument(
        "--integrator",
        default="path",
        help='Override the scene\'s $integrator default so mitsuba can load it '
        '(only used for scene construction, not for the generated pbrt output; default: "path")',
    )
    args = parser.parse_args()

    xml_path = args.xml_file.resolve()
    if not xml_path.exists():
        sys.exit(f"Mitsuba scene not found: {xml_path}")

    stem = xml_path.stem
    scene_out = (args.output or (TOOLS_DIR / "output" / f"{stem}_scene.pbrt")).resolve()

    def rel(path: Path) -> str:
        try:
            return str(path.relative_to(TOOLS_DIR))
        except ValueError:
            return str(path)

    print(f"Parsing {rel(xml_path)}")
    root = ET.parse(xml_path).getroot()

    print(f"Building scene {rel(scene_out)} from template {rel(TEMPLATE_SCENE)}")
    pbrt_text = build_scene(root, args.target_id, xml_path, args.integrator)

    scene_out.parent.mkdir(parents=True, exist_ok=True)
    scene_out.write_text(pbrt_text)

    print(f"Done: {rel(scene_out)}")


if __name__ == "__main__":
    main()
