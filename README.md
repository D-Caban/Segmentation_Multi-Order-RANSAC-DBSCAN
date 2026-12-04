# Segmentation — Multi-Order RANSAC + selectable objects + VoxelMind

CLI-first Python package (`seg3d`) for point-cloud / Gaussian-splat segmentation,
plus **VoxelMind** (`seg3d.scene`): a voxel scene graph you can ask questions about.

| Command | Purpose |
|---|---|
| `seg3d run` | Classic multi-order plane RANSAC + residual DBSCAN |
| `seg3d selectables` (`objects`) | Structure planes + affinity-graph residual objects → **per-object PLYs** for LichtFeld |
| `seg3d scene` | VoxelMind scene graph (objects, racks/slots, aisles, doors, open floor, headroom) |
| `seg3d ask` | Plain-language question about a scene graph (Claude tool use, or offline rules) |
| `seg3d deliver` | Floor plan (SVG + DXF) and audit report (HTML) from a scene graph |
| `seg3d mcp` | Serve a scene graph's spatial tools over MCP (Claude Desktop, Claude Code, other agents) |

```text
Gaussian / PLY
  → preprocess
  → RANSAC planes (structure)
  → kNN affinity graph on residuals (or adaptive DBSCAN)
  → merge tiny / cap object count
  → shape hints + coarse semantic tags
  → objects/*.ply + manifest.json
```

## Install

Python 3.10+ recommended (Open3D wheels).

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Selectable objects (recommended for LichtFeld)

```bash
seg3d selectables \
  --input scene_gaussians.ply \
  --out output/selectables \
  --skip-downsample \
  --plane-dist 0.03 \
  --max-planes 6 \
  --min-object-points 200 \
  --max-objects 80
```

Gaussian (Graphdeco) training PLYs are detected when `opacity`, `scale_*`, `rot_*`, and `f_dc_*` exist. Use `--skip-downsample` so those attributes survive on each object PLY.

### Outputs (`selectables`)

| Path | Contents |
|---|---|
| `objects/structure_XX.ply` | Large RANSAC planes (architecture) |
| `objects/object_XXX.ply` | Residual object clusters (furniture-like, etc.) |
| `manifest.json` | id, label, shape, aabb, centroid, path, counts |
| `overview.ply` | Full working cloud colored by object |
| `labels.npy` | Per-point labels (optional; LichtFeld does **not** use this as groups) |

### Import into LichtFeld Studio

1. Open the export folder (e.g. `C:\Users\DanielCaban\Downloads\seg3d-selectables-faber\`).
2. Import **each** PLY under `objects\` as its **own model / layer**.
3. Select / hide / group models in the LichtFeld UI. Do not expect `labels.npy` alone to create selectable groups.

### Up axis

Floor / ceiling labels need to know which way is up. `--up-axis auto` (default)
takes the normal of the dominant floor plane, so Y-up splats (COLMAP / Graphdeco)
and Z-up scans both label correctly. Force it with `--up-axis y` (or `x`, `z`, `-y`, …).
`manifest.json` records the result under `up_axis`.

## VoxelMind app: upload any scan

```bash
seg3d serve --open            # http://127.0.0.1:8765 — drop a file, get the voxel model + scene graph + Ask panel
seg3d voxelize -i site.e57 -o out/       # same pipeline headless: out/scene.json + out/voxels.json (imperial)
seg3d convert  -i site.laz -o site.ply   # any supported format -> PLY for `seg3d selectables`
```

| Kind | Formats | Notes |
|---|---|---|
| Point clouds | `.e57` `.las` `.laz` `.ply` `.pcd` `.pts` `.xyz` `.txt` `.csv` | E57: multi-scan, scan poses applied, cartesian or spherical, colour + intensity. LAS 1.0–1.4 (formats 0–10), keeps ASPRS classification. PCD ascii / binary / binary_compressed. |
| Meshes | `.obj` `.stl` `.glb` `.gltf` `.ply` with faces | Area-weighted surface sampling; vertex colours / base colour kept; glTF node transforms applied. No Draco/meshopt. |
| Gaussian splats | 3DGS training `.ply`, `.splat`, `.spz` (v1–3) | Splat centres with SH-DC colour; transparent floaters (opacity < 0.1) dropped. |
| Not supported | `.rcp` `.rcs` (Autodesk ReCap), `.fbx`, `.ksplat`, `.sog` | The error says how to export a supported format. |

The readers are pure numpy (no Open3D needed). `.laz` needs `pip install "laspy[lazrs]"`; when `pye57` / `laspy` are
installed (`pip install -e ".[formats]"`) they are used in preference to the built-in readers.

Pipeline per upload: read → thin evenly to ≤ 5 M points → units (auto: metres, or mm for coordinates over 2 km;
pick feet / US survey feet for most US LAS) → recentre georeferenced coordinates → up axis → floor / ceiling /
walls (RANSAC, thick walls give two faces) → objects (26-connected voxel components) → geometric class rules →
racks, aisles, doors (one per opening), spaces, relations → voxel model (size adapts to the scan, 1–6 in, aiming for
about 5 points per voxel; per-class gap closing; scan RGB per voxel when the file has colour, otherwise class
materials) → imperial `scene.json` / `voxels.json`.

Class labels are geometric rules tuned for warehouses and simple interiors (column, rack, pallet, forklift,
table, chair, furniture, partition). They are not a trained model: other scenes produce mostly `unclassified`
objects, which still get dimensions, positions, spaces and relations.

App server: Python standard library only, binds to 127.0.0.1 by default, uploads are deleted after processing
and jobs expire after 6 h. For a shared deployment put it behind HTTPS and authentication. Set
`ANTHROPIC_API_KEY` on the server to let the page answer with Claude (the page runs the tool loop; the server only
relays the Messages API call); without it, answers come from the rule-based router.

## VoxelMind: ask your point cloud

```bash
seg3d selectables -i warehouse.ply -o out/sel          # segmentation (Open3D)
seg3d scene --selectables out/sel -o out/scene.json    # scene graph (numpy + scipy only)
seg3d ask out/scene.json "Can a 1.5 m reach truck use every aisle right now?"
```

Or skip segmentation: `seg3d scene -i cloud.ply -o scene.json` (own RANSAC envelope).

It follows a capture → **understand → deliver → act** cycle. The understand layer
is points → segments → semantics → objects → **spaces → scene graph with relationships**,
and the relationships are what the agent reasons with.

1. **Frame**: rotate a copy to Z-up (`seg3d.orient`).
2. **Envelope**: floor / ceiling / walls from seg3d structure planes. A "wall" is accepted
   only if it sits on the outer hull and spans most of the height, so a rack face or shelf
   that RANSAC called a wall stays an object.
3. **Instances**: 26-connected components on a 0.2 m voxel grid. Each instance lists the
   seg3d selectables (`parts`) it contains, so viewers can highlight their own objects.
4. **Classes** (geometric rules, v0, with confidence): always column and interior partition
   (L / T wall junctions are split into planes); warehouse pack (clear height > 4.5 m): rack,
   forklift, pallet; indoor pack: chair, table, furniture. Otherwise the seg3d label.
   These are size/shape rules, not a trained classifier.
5. **Analytics**: rack bays, beam levels and per-slot occupancy; aisles and obstructions;
   wall openings (dock doors); open-floor grid; headroom.
6. **Spaces + relationships** (`seg3d.scene.spatial`): free floor (body-height band 0.1–2.0 m,
   10 cm grid) is split into spaces (rooms / zones) where openings are narrower than 1.2 m;
   relations `in`, `connects_to` (width, via door), `on_top_of`, `next_to`, `blocks`; clutter per space.
7. **Tools + Q&A**: 21 deterministic tools (`seg3d.scene.tools`), grouped like the questions people ask:
   - understand: summary, objects, spaces, relationships, counts per space, MEP systems
   - measure: distances, clearance, wall areas (paint), rack utilization, empty slots, accessibility audit
   - plan: `plan_route` (shortest route for a given width, with time, narrowest point, spaces / aisles
     crossed; if blocked, the widest vehicle that fits), vehicle checks per aisle / door, free floor
   - deliver: floor plan SVG / DXF (layers: walls, partitions, doors, racks, empty slots, ...) and an
     HTML audit report (`seg3d.scene.deliver`)

   Door widths are measured from the points (±5–15 cm on synthetic scans); route clearances elsewhere
   are conservative by up to one grid cell per side.
8. **Q&A**: the model never measures; it picks tools and words the answer.
   with `ANTHROPIC_API_KEY` set, Claude picks tools (`VOXELMIND_MODEL`, default
   `claude-sonnet-5-5`); without it a keyword router answers with the same tools.
   Answers return `highlight` (object, space and door ids, seg3d part ids, boxes, markers,
   route paths, floor areas) in the **original** coordinate frame, plus a `trace` of every tool call.

### MCP (use the tools from your own AI)

```json
{"mcpServers": {"voxelmind": {"command": "seg3d", "args": ["mcp", "/abs/path/scene.json"]}}}
```

Synthetic test scenes (exact ground truth): `seg3d.scene.synth.make_warehouse` (40 × 25 m,
409k points with MEP) and `make_office` (20 × 12 m, 3 rooms, 3 doors, one too narrow for a wheelchair).
On 60 random warehouses (30–95 % rack fill, half Y-up) the scene graph matched ground truth
exactly: racks, all 480 slot states, columns, forklifts, floor pallets, dock doors (width
±0.15 m, height ±0.15 m). On 40 offices: rooms, doors (±0.15 m), partitions, chairs, tables and
room connections all matched. That is synthetic data; real scans need a labelled benchmark
before accuracy claims.

Known limit: objects that touch (a chair pushed under a desk, a monitor on a table) form one
voxel instance unless seg3d (or a learned segmenter) splits them first. Results depend on the
quality of that delineation.

### MEP: pipes, ducts, trays, conduit, lights → systems (`seg3d.scene.mep`)

Anything hung from the structure (nothing within 2.2 m of the floor), plus risers that feed it,
is segmented separately from floor objects, so overhead services never count as racks or block aisles.

1. **Runs**: candidate points on an 8 cm grid; each voxel joins the axis (x, y, z) of the longest
   straight run through it when that run is ≥ 0.45 m and clearly longer than the next axis
   (plates such as diffusers and tees stay blobs). Gaps are bridged only along a run's own axis.
2. **Cross-sections**: per run, a circle fit (RANSAC start, Gauss-Newton, outlier trim) against a
   rectangle fit (open top allowed: scanners rarely see the top of a duct). Round runs report the
   outside diameter, corrected for range noise with the Rice mean (noise measured on the scan's own
   duct faces and large pipes), and snap to NPS pipe or EMT sizes; rectangles give width × height.
3. **Elements** (ids `M1`..): `pipe`, `conduit`, `duct` (rect or round), `cable_tray`, `light`,
   `sprinkler` (blob under a small pipe), `diffuser` (flat blob under a vertical drop), `hanger`
   (thin rod reaching the roof), `fitting`. Each has size, length, start/end, bottom and top
   elevation (BOP / BOD), slope, `connects_to`, `supported_by` / `holds`; terminals `serve` the space below.
4. **Systems** (`scene["systems"]`): contact graph (plus end-gap bridging) → fire protection (has heads),
   HVAC supply (rect duct feeding drops / diffusers) or return, electrical (tray + conduit), lighting
   (fixtures in rows), plumbing (other pipe). Each lists counts, run length by size and lowest elevation.
5. **Tools**: `list_systems`, `get_system`, `lowest_overhead` (aisle or rectangle); `clearance_at`
   now stops at the underside of overhead MEP (`overhead_bottom_cm` grid).

Synthetic warehouse (`make_warehouse(mep=True)`, the default): 4 in wet riser and cross main, eight
1-1/4 in branch lines with 80 pendent heads, 24 × 16 in supply duct with 10 in drops and diffusers,
20 × 20 in return, 12 × 4 in tray with 3/4 in EMT, three rows of 4 ft high-bays, 2 in domestic water,
121 hangers, 8 mm range noise. On 42 random warehouses (30–95 % rack fill): every system found
with the right type, run recall ≥ 97 % and precision ≥ 95 % per system, worst size error 0.15 in
(pipe OD), 0.18 in (ducts), 0.37 in (3/4 in conduit); all 80 heads, 4 diffusers and 15 fixtures
found; hangers exact on 40 of 42 (±1 on two); racks, pallets, forklifts unchanged. 10 Y-up copies:
same systems and terminal counts.

**From an Open3D segmentation** (`seg3d selectables` → `seg3d scene --selectables DIR`): the export is
downsampled and outlier-filtered, which strips hanger rods, sprinkler heads and conduit, so the scene
graph transfers the export's labels back onto the full-resolution scan by nearest neighbour (the
manifest's `source`, or `--points scan.ply`). Horizontal planes count as floor / roof only at the bottom /
top of the scan, and walls or roof the segmenter spent no plane on are found by the scene graph itself.
Tested with Open3D 0.20: same results as above on the MEP warehouse, through the CLI and the Open Reality
Twin API.

### Interop: NetworkX and OpenUSD (`seg3d.scene.interop`)

```bash
pip install -e ".[interop]"          # networkx, usd-core, trimesh, shapely, rtree
seg3d export scene.json --usd warehouse.usda --graph warehouse.graphml
```

Scene graph → `networkx.MultiDiGraph` (objects, MEP elements, spaces, doors, aisles and systems as
nodes; relations as edges) and → an OpenUSD stage (Z-up, metres or feet): one prim per object
(cylinders for round runs) under `/World/{Structure,Objects,MEP/<system>,Spaces}` with
`semantics:class`, `semantics:confidence`, `vm:*` measurements and USD relationships `vm:partOf`,
`vm:connectsTo`, `vm:supportedBy`, `vm:in`, `vm:serves`. It follows the semantic point cloud → OpenUSD
scene graph pattern taught by Florent Poux (3D Geodata Academy); the stage opens in Omniverse or usdview.

Limits: rules tuned on synthetic data; a real labelled benchmark comes before accuracy claims.
Runs must be parallel to the building grid (the walls give the yaw). A 3/4 in conduit under 8 mm
noise is sized within 0.4 in but its nominal size flips between 1/2 and 3/4 in; a pipe-column
(Lally) and a riser look alike. No clash or clearance checks yet (next step).

## Performance

The residual affinity graph is vectorized (one batched `cKDTree` query + `scipy.sparse`
connected components). It reproduces the old per-point loop exactly (see
`tests/test_graph.py`). On a 2-core machine: 300k points in ~3 s, 2M points (full graph with normals) in ~27 s. The old loop spent ~2 min on the affinity step alone at 2M points, before the per-point neighbor search and Python dict work.

## Tests

Format readers are tested by writing each format in its own layout and reading it back (E57 with pages, CRC
slots, bit-packed integers and scan poses; LAS 1.2 / 1.4; PCD incl. LZF; OBJ / STL / GLB; .splat / .spz), plus a
mesh room → scene graph check and an upload round trip through the app server.

```bash
pytest            # Open3D tests skip automatically when Open3D is not installed
```

## Classic `seg3d run`

```bash
seg3d run --input path/to/cloud.ply --out output/run1
```

Useful knobs (defaults match historical Spyder / script values where applicable):

| Flag | Default | Meaning |
|---|---|---|
| `--outlier-nn` / `--outlier-std` | 16 / 2.0 | Statistical outlier filter |
| `--voxel` | 0.1 | Voxel downsample size (scene units) |
| `--skip-downsample` | off | Keep full resolution (keeps Gaussian attrs) |
| `--max-planes` | 6 | Sequential RANSAC plane count |
| `--plane-dist` | 0.02 | RANSAC inlier distance |
| `--min-inliers` | 50 | Skip / stop if plane too small |
| `--dbscan-eps` | 0.05 | Residual clustering radius (`run` only) |
| `--min-object-points` | 200 | Drop/merge tiny objects (`selectables`) |
| `--max-objects` | 80 | Cap residual objects (`selectables`) |
| `--method` | `graph` | `graph` affinity CC or adaptive `dbscan` |

Distances are in **input coordinate units** (often meters). Tune to scene scale.

## Legacy script

`Segmentation_Multi_Order_RANSAC.py` is the original interactive Spyder-style notebook script. Prefer `seg3d`.

## Related local work (DCMG3D)

- Spyder R&D: `MG3D Dropbox/Daniel Caban/R&D/Spyder/3DGS_1.py`
- SplatGraph: Downloads `splatgraph_spyder_starter` — affinity / scene-graph ideas reused conceptually
- LichtFeld Studio: separate install; load per-object PLYs as models
