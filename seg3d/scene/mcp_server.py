"""Minimal MCP server (stdio, JSON-RPC 2.0) exposing VoxelMind tools for one scene.

Lets any MCP client (Claude Desktop, Claude Code, other agents) use the same
deterministic spatial tools. No dependency on the `mcp` SDK.

    seg3d mcp path/to/scene.json

Claude Desktop config (claude_desktop_config.json):
    {"mcpServers": {"voxelmind": {"command": "seg3d", "args": ["mcp", "/abs/path/scene.json"]}}}
"""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from .deliver import audit_report_html, floor_plan_svg
from .tools import TOOL_DEFS, SceneTools

PROTOCOL = "2025-06-18"


def _tool_list() -> list[dict]:
    tools = [{"name": n, "description": d, "inputSchema": s} for n, d, s in TOOL_DEFS]
    tools.append({"name": "floor_plan_svg", "description": "Floor plan of the scan as SVG text (walls, doors, objects, aisles, spaces).",
                  "inputSchema": {"type": "object", "properties": {}}})
    tools.append({"name": "audit_report_html", "description": "Hand-over audit report (accessibility, spaces, racks, aisles, doors, walls) as HTML.",
                  "inputSchema": {"type": "object", "properties": {}}})
    return tools


def handle(msg: dict, tools: SceneTools) -> dict | None:
    mid, method = msg.get("id"), msg.get("method")
    if mid is None:  # notification (e.g. notifications/initialized): no response
        return None
    try:
        if method == "initialize":
            result: Any = {"protocolVersion": msg.get("params", {}).get("protocolVersion", PROTOCOL),
                           "capabilities": {"tools": {}},
                           "serverInfo": {"name": "voxelmind", "version": "0.3.0"},
                           "instructions": "Spatial tools over one segmented 3D scan. Coordinates are metres, Z up. "
                                           "Use tools for every number; cite ids (R1, D2, S3)."}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": _tool_list()}
        elif method == "tools/call":
            p = msg.get("params", {})
            name, args = p.get("name"), p.get("arguments") or {}
            if name == "floor_plan_svg":
                text = floor_plan_svg(tools.S)
            elif name == "audit_report_html":
                text = audit_report_html(tools.S)
            elif name in tools.fns:
                text = json.dumps(tools.call(name, args))
            else:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"Unknown tool {name}"}}
            result = {"content": [{"type": "text", "text": text}], "isError": '"error"' in text[:40]}
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}
    except Exception as exc:  # noqa: BLE001 — report, keep serving
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(exc)[:300]}}


def serve(scene: dict, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
    tools = SceneTools(scene)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}) + "\n")
            stdout.flush()
            continue
        out = handle(msg, tools)
        if out is not None:
            stdout.write(json.dumps(out) + "\n")
            stdout.flush()
