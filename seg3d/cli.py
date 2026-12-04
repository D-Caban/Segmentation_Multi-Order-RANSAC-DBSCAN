"""CLI entrypoint: seg3d run | selectables | objects | scene | export | ask | deliver | mcp | convert | voxelize | serve"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Open3D-backed modules are imported inside the commands that need them, so
# `seg3d scene` / `seg3d ask` run with numpy + scipy only.


def _add_preprocess_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-center", action="store_true", help="Do not translate cloud to origin")
    p.add_argument("--skip-outlier", action="store_true")
    p.add_argument("--outlier-nn", type=int, default=16)
    p.add_argument("--outlier-std", type=float, default=2.0)
    p.add_argument("--voxel", type=float, default=0.1, help="Voxel size for downsample (0 to skip)")
    p.add_argument("--skip-downsample", action="store_true", help="Keep all points (preserves Gaussian attrs)")
    p.add_argument("--skip-normals", action="store_true")


def _add_plane_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-planes", type=int, default=6)
    p.add_argument("--plane-dist", type=float, default=0.02, help="RANSAC point-to-plane distance")
    p.add_argument("--ransac-n", type=int, default=3)
    p.add_argument("--ransac-iters", type=int, default=1000)
    p.add_argument("--min-inliers", type=int, default=50)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="seg3d",
        description="Segment point clouds / Gaussian splat PLYs (planes, objects, selectables)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run multi-order RANSAC + residual DBSCAN")
    run.add_argument("--input", "-i", required=True, help="Input .ply / .pcd (or Gaussian training PLY)")
    run.add_argument("--out", "-o", required=True, help="Output directory")
    _add_preprocess_args(run)
    _add_plane_args(run)
    run.add_argument("--dbscan-eps", type=float, default=0.05)
    run.add_argument("--dbscan-min-points", type=int, default=5)
    run.add_argument("--skip-dbscan", action="store_true")
    run.add_argument("--keep-centered", action="store_true", help="Export in centered coordinates")

    for name, help_text in (
        ("selectables", "Export selectable per-object Gaussian PLYs + manifest"),
        ("objects", "Alias for selectables"),
    ):
        sel = sub.add_parser(name, help=help_text)
        sel.add_argument("--input", "-i", required=True)
        sel.add_argument("--out", "-o", required=True)
        _add_preprocess_args(sel)
        _add_plane_args(sel)
        sel.add_argument(
            "--method",
            choices=("graph", "dbscan"),
            default="graph",
            help="Residual clustering: affinity graph CC (default) or adaptive DBSCAN",
        )
        sel.add_argument("--min-object-points", type=int, default=200)
        sel.add_argument("--max-objects", type=int, default=80, help="Cap residual object count")
        sel.add_argument("--graph-knn", type=int, default=12)
        sel.add_argument("--graph-point-limit", type=int, default=80_000)
        sel.add_argument(
            "--residual-voxel",
            type=float,
            default=0.0,
            help="Voxel size for residual clustering (0 = auto when over point limit)",
        )
        sel.add_argument("--dbscan-eps-factor", type=float, default=2.5)
        sel.add_argument("--dbscan-min-points", type=int, default=20)
        sel.add_argument("--include-noise", action="store_true")
        sel.add_argument("--keep-centered", action="store_true")
        sel.add_argument("--no-labels-npy", action="store_true")
        sel.add_argument("--up-axis", default="auto", choices=("auto", "x", "y", "z", "-x", "-y", "-z"),
                         help="Gravity direction for floor/ceiling labels (auto = detect from the floor plane)")

    sc = sub.add_parser("scene", help="Build a VoxelMind scene graph (from a selectables export or a point cloud)")
    src = sc.add_mutually_exclusive_group(required=True)
    src.add_argument("--selectables", help="Folder written by `seg3d selectables` (needs labels.npy)")
    sc.add_argument("--points", help="With --selectables: the full-resolution scan; labels are transferred to it "
                                     "by nearest neighbour so thin MEP (rods, heads, conduit) survives")
    src.add_argument("--input", "-i", help="Point cloud .ply (standalone mode, own RANSAC envelope)")
    sc.add_argument("--out", "-o", required=True, help="Output scene.json")
    sc.add_argument("--up-axis", default="auto", choices=("auto", "x", "y", "z", "-x", "-y", "-z"))
    sc.add_argument("--no-voxels", action="store_true", help="Omit the voxel payload used by the standalone viewer")

    dv = sub.add_parser("deliver", help="Floor plan (SVG + DXF) and audit report (HTML) from a scene.json")
    dv.add_argument("scene")
    dv.add_argument("--out", "-o", required=True, help="Output folder")

    mc = sub.add_parser("mcp", help="Serve a scene.json's spatial tools over MCP (stdio) for Claude Desktop / other agents")
    mc.add_argument("scene")

    ak = sub.add_parser("ask", help="Ask a question about a scene.json")
    ak.add_argument("scene", help="scene.json from `seg3d scene`")
    ak.add_argument("question")
    ak.add_argument("--mode", default="auto", choices=("auto", "claude", "rules"),
                    help="auto = Claude when ANTHROPIC_API_KEY is set, else rules")

    cv = sub.add_parser("convert", help="E57 / LAS / LAZ / PCD / PTS / XYZ / OBJ / STL / GLB / .splat / .spz -> PLY")
    cv.add_argument("--input", "-i", required=True)
    cv.add_argument("--out", "-o", required=True, help="Output .ply")
    cv.add_argument("--max-points", type=int, default=0, help="Thin to at most N points (0 = keep all)")
    cv.add_argument("--mesh-points", type=int, default=1_500_000, help="Surface samples for meshes")

    ex = sub.add_parser("export", help="scene.json -> OpenUSD stage (.usda/.usdc) and/or graph (.graphml/.json)")
    ex.add_argument("scene", help="scene.json (metric from `seg3d scene`, or imperial from `seg3d voxelize`)")
    ex.add_argument("--usd", help="Write an OpenUSD stage (needs usd-core)")
    ex.add_argument("--graph", help="Write the scene graph as GraphML or node-link JSON (needs networkx)")
    vx = sub.add_parser("voxelize", help="Any supported scan -> VoxelMind scene.json + voxels.json (imperial)")
    vx.add_argument("--input", "-i", required=True)
    vx.add_argument("--out", "-o", required=True, help="Output folder")
    vx.add_argument("--units", default="auto", choices=("auto", "m", "ft", "usft", "in", "cm", "mm"),
                    help="Units of the file's coordinates (auto: metres, or mm for very large numbers)")
    vx.add_argument("--up-axis", default="auto", choices=("auto", "x", "y", "z", "-x", "-y", "-z"))
    vx.add_argument("--max-points", type=int, default=5_000_000)

    sv = sub.add_parser("serve", help="Run the VoxelMind app (upload a scan in the browser)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--open", action="store_true", help="Open the app in the default browser")

    return p


def _preprocess_from_args(args: argparse.Namespace) -> "PreprocessConfig":  # noqa: F821
    from .preprocess import PreprocessConfig

    voxel = 0.0 if args.skip_downsample else args.voxel
    return PreprocessConfig(
        center=not args.no_center,
        outlier_nn=args.outlier_nn,
        outlier_std=args.outlier_std,
        skip_outlier=args.skip_outlier,
        voxel_size=voxel,
        skip_downsample=args.skip_downsample or args.voxel <= 0,
        skip_normals=args.skip_normals,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "scene":
        from .scene import build_scene, build_scene_from_selectables
        from .scene.plyio import read_ply_xyz

        if args.selectables:
            scene, _ = build_scene_from_selectables(args.selectables, points=args.points, include_voxels=not args.no_voxels)
        else:
            scene, _ = build_scene(read_ply_xyz(args.input), up_axis=args.up_axis, name=Path(args.input).name,
                                   include_voxels=not args.no_voxels)
        Path(args.out).write_text(json.dumps(scene, separators=(",", ":")), encoding="utf-8")
        print(json.dumps({"out": args.out, "counts": scene["counts"], "doors": len(scene["doors"]),
                          "aisles": len(scene["aisles"]), "up": scene["frame"]["up"]}, indent=2))
        return 0

    if args.command == "export":
        from .scene.interop import write_graph, write_usd

        scene = json.loads(Path(args.scene).read_text(encoding="utf-8"))
        if not (args.usd or args.graph):
            parser.error("export: give --usd and/or --graph")
        done = {}
        if args.usd:
            done["usd"] = str(write_usd(scene, args.usd))
        if args.graph:
            done["graph"] = str(write_graph(scene, args.graph))
        print(json.dumps(done, indent=2))
        return 0

    if args.command == "convert":
        from .formats import load_any, write_ply

        cloud = load_any(args.input, max_points=args.max_points or None, mesh_points=args.mesh_points)
        write_ply(args.out, cloud)
        print(json.dumps({"out": args.out, **{k: v for k, v in cloud.info.items() if isinstance(v, (int, float, str))}}, indent=2))
        return 0

    if args.command == "voxelize":
        from .scene.render import process_file

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        sc, vox = process_file(args.input, units=args.units, up_axis=args.up_axis, max_points=args.max_points,
                               progress=lambda s: print(f"  {s}…", file=sys.stderr))
        (out / "scene.json").write_text(json.dumps(sc, separators=(",", ":")), encoding="utf-8")
        (out / "voxels.json").write_text(json.dumps(vox, separators=(",", ":")), encoding="utf-8")
        print(json.dumps({"out": str(out), "voxels": vox["n"], "voxel_in": round(vox["voxel_size_ft"] * 12, 2),
                          "counts": sc["counts"], "colour": vox["colour_source"], "source": sc["source"]}, indent=2))
        return 0

    if args.command == "serve":
        from .app import serve

        serve(args.host, args.port, args.open)
        return 0

    if args.command == "deliver":
        from .scene.deliver import write_deliverables

        scene = json.loads(Path(args.scene).read_text(encoding="utf-8"))
        print(json.dumps(write_deliverables(scene, args.out), indent=2))
        return 0

    if args.command == "mcp":
        from .scene.mcp_server import serve

        serve(json.loads(Path(args.scene).read_text(encoding="utf-8")))
        return 0

    if args.command == "ask":
        from .scene import ask

        scene = json.loads(Path(args.scene).read_text(encoding="utf-8"))
        res = ask(args.question, scene, mode=args.mode)
        print(res["answer"])
        print(f"\n[{res['mode']}] tools: {', '.join(res['tools']) or '-'}", file=sys.stderr)
        return 0

    from .graph import GraphConfig
    from .objects import ObjectConfig
    from .pipeline import PipelineConfig, run_pipeline
    from .preprocess import PreprocessConfig
    from .segment import SegmentConfig
    from .selectables import SelectablesConfig, run_selectables

    if args.command == "run":
        pre = _preprocess_from_args(args)
        seg = SegmentConfig(
            max_planes=args.max_planes,
            distance_threshold=args.plane_dist,
            ransac_n=args.ransac_n,
            num_iterations=args.ransac_iters,
            min_plane_inliers=args.min_inliers,
            dbscan_eps=args.dbscan_eps,
            dbscan_min_points=args.dbscan_min_points,
            skip_dbscan=args.skip_dbscan,
        )
        cfg = PipelineConfig(
            input_path=args.input,
            output_dir=args.out,
            preprocess=pre,
            segment=seg,
            uncenter_export=not args.keep_centered,
        )
        summary = run_pipeline(cfg)
        brief = {
            "working_points": summary["working_points"],
            "planes": len(summary["planes"]),
            "clusters": len(summary["clusters"]),
            "noise_points": summary["noise_points"],
            "out": str(args.out),
            "is_gaussian": summary["is_gaussian"],
        }
        print(json.dumps(brief, indent=2))
        return 0

    if args.command in {"selectables", "objects"}:
        pre = _preprocess_from_args(args)
        # Selectables defaults: slightly looser plane_dist for indoor splats if user left 0.02
        plane_dist = args.plane_dist
        obj = ObjectConfig(
            segment=SegmentConfig(
                max_planes=args.max_planes,
                distance_threshold=plane_dist,
                ransac_n=args.ransac_n,
                num_iterations=args.ransac_iters,
                min_plane_inliers=args.min_inliers,
                dbscan_eps=0.15,
                dbscan_min_points=args.dbscan_min_points,
            ),
            graph=GraphConfig(knn=args.graph_knn),
            method=args.method,
            graph_point_limit=args.graph_point_limit,
            residual_voxel=args.residual_voxel,
            min_object_points=args.min_object_points,
            max_objects=args.max_objects,
            dbscan_eps_factor=args.dbscan_eps_factor,
            dbscan_min_points=args.dbscan_min_points,
        )
        cfg = SelectablesConfig(
            input_path=args.input,
            output_dir=args.out,
            preprocess=pre,
            objects=obj,
            uncenter_export=not args.keep_centered,
            include_noise=args.include_noise,
            write_labels_npy=not args.no_labels_npy,
            up_axis=args.up_axis,
        )
        summary = run_selectables(cfg)
        brief = {
            "working_points": summary["working_points"],
            "object_count": summary["object_count"],
            "structure_count": summary["structure_count"],
            "selectable_count": summary["selectable_count"],
            "noise_points": summary["noise_points"],
            "out": str(args.out),
            "is_gaussian": summary["is_gaussian"],
            "manifest": str(Path(args.out) / "manifest.json"),
        }
        print(json.dumps(brief, indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
