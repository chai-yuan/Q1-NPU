#!/usr/bin/env python3
"""Build a Markdown timing/area report from Yosys + OpenSTA outputs.

Supports both `SRAM_MODE=real` (with ICS55 SRAM Liberty/macro area breakdown and
macro minimum_period checks) and `SRAM_MODE=stub` (placeholder flip-flops).
"""

import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime

SRAM_CORNER_MAP = {
    "typ_tt_1p2_25": "tt1p2v25cctyp",
    "ss_cworst_1p08_m40": "ss1p08vm40ccmax",
    "ss_rcworst_1p08_125": "ss1p08v125ccmax",
    "ss_rcworst_1p2_m40": "ss1p08vm40ccmax",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="report directory")
    parser.add_argument("--hw", default="", help="hardware generation name (e.g. v2, v3)")
    parser.add_argument("--top", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--sram-mode", default="real")
    parser.add_argument("--sram-root", default="")
    parser.add_argument("--sram-macros", default="")
    parser.add_argument("--map-corner", required=True)
    parser.add_argument("--corners", required=True, help="space separated corner list")
    parser.add_argument("--period", type=float, required=True, help="probe clock period (ns)")
    parser.add_argument("--uncertainty", default="", help="clock uncertainty (ns)")
    parser.add_argument("--io-delay", default="", help="optional IO delay (ns)")
    parser.add_argument("--out-load", default="", help="optional output load (pF)")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--synth-log", required=True)
    parser.add_argument("--netlist", required=True)
    parser.add_argument("--liberty", default="", help="liberty file (metadata)")
    return parser.parse_args()


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as stream:
            return stream.read()
    except OSError as error:
        print(f"summarize: cannot read {path}: {error}", file=sys.stderr)
        return ""


def parse_sram_exact_area(sram_root, macro, map_corner):
    if not sram_root:
        return None
    sc = SRAM_CORNER_MAP.get(map_corner, "ss1p08v125ccmax")
    lib_path = os.path.join(sram_root, macro, "lib", f"{macro}_{sc}.lib")
    if not os.path.isfile(lib_path):
        return None
    m = re.search(r"\barea\s*:\s*([0-9.Ee+-]+)\s*;", read_text(lib_path))
    return float(m.group(1)) if m else None


def parse_synthesis(synth_log, sram_macros, sram_root="", map_corner=""):
    """Return logic + SRAM macro area/cell statistics from the last `stat` section."""
    text = read_text(synth_log)
    sections = re.split(r"^=== .* ===$", text, flags=re.MULTILINE)
    stat = sections[-1] if len(sections) > 1 else text

    total_area = None
    matches = re.findall(r"Chip area for module '[^']*':\s*([0-9.]+)", stat)
    if not matches:
        matches = re.findall(r"Chip area for module '[^']*':\s*([0-9.]+)", text)
    if matches:
        total_area = float(matches[-1])

    sram_set = set(sram_macros)
    cell_counts = {}
    cell_areas = {}
    for line in stat.splitlines():
        match = re.match(r"^\s*(\d+)\s+([0-9][0-9.Ee+-]*)\s+(\S+)\s*$", line)
        if match:
            count = int(match.group(1))
            area_val = float(match.group(2))
            cell = match.group(3)
            if cell == "cells" or cell.startswith("$"):
                continue
            cell_counts[cell] = cell_counts.get(cell, 0) + count
            cell_areas[cell] = cell_areas.get(cell, 0.0) + area_val

    sram_entries = []
    sram_area = 0.0
    sram_count = 0
    for cell in sorted(cell_counts):
        if cell in sram_set or "sram" in cell.lower():
            cnt = cell_counts[cell]
            exact_unit = parse_sram_exact_area(sram_root, cell, map_corner)
            ar = (exact_unit * cnt) if exact_unit is not None else cell_areas.get(cell, 0.0)
            sram_entries.append((cell, cnt, ar))
            sram_area += ar
            sram_count += cnt

    std_counts = {
        c: n for c, n in cell_counts.items() if c not in {e[0] for e in sram_entries}
    }
    std_total = sum(std_counts.values()) if std_counts else None
    dffs = sum(
        count
        for cell, count in std_counts.items()
        if cell.startswith(("DFF", "SDFF", "EDFF"))
    )
    combinational = std_total - dffs if std_total is not None else None
    logic_area = (total_area - sram_area) if total_area is not None else None
    top_cells = sorted(std_counts.items(), key=lambda item: (-item[1], item[0]))[:10]

    return {
        "total_area": total_area,
        "logic_area": logic_area,
        "sram_area": sram_area,
        "sram_count": sram_count,
        "sram_entries": sram_entries,
        "std_total": std_total,
        "dffs": dffs,
        "combinational": combinational,
        "top_cells": top_cells,
    }


def parse_sram_min_period_ns(sram_root, sram_macros, corner):
    """Extract worst nominal-slew `minimum_period` (ns) across instantiated SRAM macros."""
    if not sram_root or not sram_macros:
        return None, None
    sc = SRAM_CORNER_MAP.get(corner)
    if not sc:
        return None, None
    worst_mp = None
    worst_macro = None
    for macro in sram_macros:
        lib_path = os.path.join(sram_root, macro, "lib", f"{macro}_{sc}.lib")
        if not os.path.isfile(lib_path):
            continue
        text = read_text(lib_path)
        for blk in re.finditer(
            r"timing_type\s*:\s*minimum_period\s*;.*?values\s*\(\s*\"([^\"]+)\"",
            text,
            flags=re.DOTALL,
        ):
            nums = [float(x.strip()) for x in blk.group(1).split(",") if x.strip()]
            if nums:
                # index 1 (~0.05ns clock slew) or index 0 (0.008ns ideal clock slew)
                mp = nums[0]
                if worst_mp is None or mp > worst_mp:
                    worst_mp = mp
                    worst_macro = macro
    return worst_mp, worst_macro


def parse_sta_json(path):
    """Return max-delay checks sorted by slack (worst first)."""
    try:
        with open(path, "r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        print(f"summarize: cannot parse {path}: {error}", file=sys.stderr)
        return []

    paths = []
    for check in data.get("checks", []):
        if check.get("path_type") not in (None, "max"):
            continue
        slack = check.get("slack")
        arrival = check.get("data_arrival_time")
        paths.append(
            {
                "startpoint": check.get("startpoint", ""),
                "endpoint": check.get("endpoint", ""),
                "group": check.get("path_group", ""),
                "slack_ns": None if slack is None else slack * 1e9,
                "arrival_ns": None if arrival is None else arrival * 1e9,
                "source_path": check.get("source_path", []),
            }
        )
    paths.sort(
        key=lambda path: (
            path["slack_ns"] is None,
            path["slack_ns"] if path["slack_ns"] is not None else 0.0,
        )
    )
    return paths


def start_net(path):
    sp = path.get("startpoint", "")
    if "sram" in sp.lower():
        for entry in path.get("source_path", []):
            pin = entry.get("pin", "")
            if "/Q" in pin:
                return pin
        return sp
    for entry in path.get("source_path", []):
        net = entry.get("net")
        if net:
            return net
    return None


def endpoint_q_net(netlist_text, endpoint):
    if "sram" in endpoint.lower():
        return endpoint
    instance = endpoint.split("/")[0]
    if not instance:
        return None
    match = re.search(
        r"\b" + re.escape(instance) + r"\s*\([^;]*?\.Q\s*\(\s*([^)\s]+)\s*\)",
        netlist_text,
        re.DOTALL,
    )
    return match.group(1) if match else None


def fmax_mhz(period_ns, slack_ns):
    if slack_ns is None:
        return None
    critical_path = period_ns - slack_ns
    if critical_path <= 0:
        return None
    return 1000.0 / critical_path


def format_number(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def main():
    args = parse_args()
    corners = args.corners.split()
    sram_macros = args.sram_macros.split()
    period = args.period
    unc_ns = float(args.uncertainty) if args.uncertainty else 0.0

    area_info = parse_synthesis(
        args.synth_log, sram_macros, args.sram_root, args.map_corner
    )
    netlist_text = read_text(args.netlist)
    instantiated_srams = [e[0] for e in area_info["sram_entries"]] or sram_macros

    results = {}
    missing = []
    for corner in corners:
        json_path = os.path.join(args.run_dir, f"sta_{corner}.json")
        if not os.path.isfile(json_path):
            missing.append(json_path)
            continue
        paths = parse_sta_json(json_path)
        if not paths:
            missing.append(json_path + " (no max paths)")
            continue
        worst = paths[0]
        path_fmax = fmax_mhz(period, worst["slack_ns"])
        sram_mp_ns, sram_mp_macro = (
            parse_sram_min_period_ns(args.sram_root, instantiated_srams, corner)
            if args.sram_mode == "real"
            else (None, None)
        )
        sram_mp_fmax = (
            1000.0 / (sram_mp_ns + unc_ns)
            if sram_mp_ns is not None and (sram_mp_ns + unc_ns) > 0
            else None
        )
        eff_fmax = path_fmax
        if sram_mp_fmax is not None and (eff_fmax is None or sram_mp_fmax < eff_fmax):
            eff_fmax = sram_mp_fmax

        results[corner] = {
            "paths": paths,
            "worst": worst,
            "path_fmax": path_fmax,
            "sram_mp_ns": sram_mp_ns,
            "sram_mp_macro": sram_mp_macro,
            "sram_mp_fmax": sram_mp_fmax,
            "fmax": eff_fmax,
        }

    if missing:
        for item in missing:
            print(f"summarize: missing or empty STA result: {item}", file=sys.stderr)
        return 1

    worst_corner = min(
        results,
        key=lambda corner: results[corner]["fmax"]
        if results[corner]["fmax"] is not None
        else float("inf"),
    )
    worst = results[worst_corner]

    os.makedirs(args.run_dir, exist_ok=True)
    report_path = os.path.join(args.run_dir, "report.md")
    csv_path = os.path.join(args.run_dir, "summary.csv")

    with open(csv_path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "corner",
                "slack_ns",
                "arrival_ns",
                "path_fmax_mhz",
                "sram_min_period_ns",
                "effective_fmax_mhz",
            ]
        )
        for corner in corners:
            r = results[corner]
            p = r["worst"]
            writer.writerow(
                [
                    corner,
                    "" if p["slack_ns"] is None else f"{p['slack_ns']:.6f}",
                    "" if p["arrival_ns"] is None else f"{p['arrival_ns']:.6f}",
                    "" if r["path_fmax"] is None else f"{r['path_fmax']:.3f}",
                    "" if r["sram_mp_ns"] is None else f"{r['sram_mp_ns']:.4f}",
                    "" if r["fmax"] is None else f"{r['fmax']:.3f}",
                ]
            )

    lines = []
    lines.append(f"# `{args.top}` timing and area report")
    lines.append("")
    lines.append(f"- Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if args.hw:
        lines.append(f"- Hardware: `{args.hw}`")
    lines.append(f"- Top module: `{args.top}`")
    lines.append(f"- Library family: `{args.family}` ({args.map_corner} used for ABC mapping)")
    lines.append(f"- SRAM mode: `{args.sram_mode}`")
    lines.append(f"- STA corners: {', '.join(f'`{corner}`' for corner in corners)}")
    lines.append(f"- Probe clock: `{period} ns`, uncertainty `{args.uncertainty or '0'} ns`")
    if args.io_delay:
        lines.append(f"- IO delay constraint: `{args.io_delay} ns`")
    if args.out_load:
        lines.append(f"- Output load constraint: `{args.out_load} pF`")
    lines.append("- Direction: post-synthesis, ideal clock, no wire/CTS/OCV")
    lines.append("")

    lines.append("## Fmax by corner")
    lines.append("")
    if args.sram_mode == "real":
        lines.append(
            "| Corner | Worst slack (ns) | Data arrival (ns) | Path Fmax (MHz) | SRAM Min Period (ns) | **Effective Fmax (MHz)** |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for corner in corners:
            r = results[corner]
            p = r["worst"]
            lines.append(
                f"| `{corner}` | {format_number(p['slack_ns'])} | "
                f"{format_number(p['arrival_ns'])} | {format_number(r['path_fmax'], 1)} | "
                f"{format_number(r['sram_mp_ns'], 3)} | **{format_number(r['fmax'], 1)}** |"
            )
    else:
        lines.append("| Corner | Worst slack (ns) | Data arrival (ns) | Fmax (MHz) |")
        lines.append("| --- | ---: | ---: | ---: |")
        for corner in corners:
            r = results[corner]
            p = r["worst"]
            lines.append(
                f"| `{corner}` | {format_number(p['slack_ns'])} | "
                f"{format_number(p['arrival_ns'])} | {format_number(r['fmax'], 1)} |"
            )
    lines.append("")
    lines.append(
        f"**Worst corner:** `{worst_corner}` — "
        f"**Effective Fmax ≈ {format_number(worst['fmax'], 1)} MHz** "
        f"(path Fmax {format_number(worst['path_fmax'], 1)} MHz)."
    )
    lines.append("")

    lines.append("## Area breakdown")
    lines.append("")
    if area_info["std_total"] is None and area_info["total_area"] is None:
        lines.append("Area statistics were not found in the synthesis log.")
    else:
        lines.append("| Metric | Value |")
        lines.append("| --- | ---: |")
        if area_info["std_total"] is not None:
            lines.append(f"| Standard cells (logic) | {area_info['std_total']} |")
        if area_info["dffs"] is not None:
            lines.append(f"| Flip-flops | {area_info['dffs']} |")
        if area_info["combinational"] is not None:
            lines.append(f"| Combinational cells | {area_info['combinational']} |")
        if area_info["logic_area"] is not None:
            lines.append(
                f"| Logic area (µm² / mm²) | {area_info['logic_area']:.1f} / {area_info['logic_area']/1e6:.4f} |"
            )
        if area_info["sram_entries"]:
            lines.append(f"| SRAM macros | {area_info['sram_count']} |")
            lines.append(
                f"| SRAM macro area (µm² / mm²) | {area_info['sram_area']:.1f} / {area_info['sram_area']/1e6:.4f} |"
            )
        if area_info["total_area"] is not None:
            lines.append(
                f"| **Total area (µm² / mm²)** | **{area_info['total_area']:.1f} / {area_info['total_area']/1e6:.4f}** |"
            )
        lines.append("")
        if area_info["sram_entries"]:
            lines.append("Instantiated SRAM macros:")
            lines.append("")
            for macro, cnt, ar in area_info["sram_entries"]:
                lines.append(f"- `{macro}` × {cnt}: {ar:.1f} µm² ({ar/1e6:.4f} mm²)")
            lines.append("")
        if area_info["top_cells"]:
            lines.append("Most-used standard cell types:")
            lines.append("")
            for cell, count in area_info["top_cells"]:
                lines.append(f"- `{cell}`: {count}")
    lines.append("")

    lines.append(f"## Critical paths (`{worst_corner}`)")
    lines.append("")
    lines.append("| # | Start | End | Arrival (ns) | Slack (ns) | Local Fmax (MHz) |")
    lines.append("| ---: | --- | --- | ---: | ---: | ---: |")
    for index, path in enumerate(worst["paths"][: args.top_n], start=1):
        start_label = start_net(path) or path["startpoint"]
        end_label = endpoint_q_net(netlist_text, path["endpoint"]) or path["endpoint"]
        lines.append(
            f"| {index} | `{start_label}` | `{end_label}` | "
            f"{format_number(path['arrival_ns'])} | {format_number(path['slack_ns'])} | "
            f"{format_number(fmax_mhz(period, path['slack_ns']), 1)} |"
        )
    lines.append("")

    lines.append("## Files")
    lines.append("")
    for corner in corners:
        lines.append(f"- `sta_{corner}.json`, `sta_{corner}.rpt`, `sta_{corner}.log`")
    synth_log_rel = os.path.relpath(args.synth_log, args.run_dir)
    lines.append(f"- `synth.log` (`{synth_log_rel}` relative to this report)")
    lines.append(f"- Machine-readable summary: `{os.path.basename(csv_path)}`")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines))

    print(f"report: {report_path}")
    print(
        f"worst: {worst_corner}  effective_Fmax={format_number(worst['fmax'], 2)} MHz  "
        f"path_Fmax={format_number(worst['path_fmax'], 2)} MHz  "
        f"slack={format_number(worst['worst']['slack_ns'])} ns"
    )
    if area_info["total_area"] is not None:
        print(
            f"area: total={format_number(area_info['total_area'], 1)} um2  "
            f"logic={format_number(area_info['logic_area'], 1)} um2  "
            f"sram={format_number(area_info['sram_area'], 1)} um2  "
            f"cells={area_info['std_total']}  dff={area_info['dffs']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
