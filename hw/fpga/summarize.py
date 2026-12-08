#!/usr/bin/env python3
"""Summarize Vivado FPGA synthesis / implementation reports into report.md."""

import argparse
import datetime as dt
import pathlib
import re
import sys


def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def parse_timing_summary(text: str) -> dict:
    info = {
        "wns": None,
        "tns": None,
        "whs": None,
        "ths": None,
        "wpws": None,
        "tpws": None,
        "failing_setup": None,
        "total_setup": None,
    }
    if not text:
        return info

    # Match the Design Timing Summary table row:
    # WNS(ns) TNS(ns) TNS Failing Endpoints TNS Total Endpoints WHS(ns) THS(ns) ...
    m = re.search(
        r"WNS\(ns\)\s+TNS\(ns\)\s+TNS Failing Endpoints\s+TNS Total Endpoints\s+"
        r"WHS\(ns\)\s+THS\(ns\)\s+THS Failing Endpoints\s+THS Total Endpoints\s+"
        r"WPWS\(ns\)\s+TPWS\(ns\).*?\n\s*[- ]+\s*\n\s*"
        r"([+-]?\d+(?:\.\d+)?|NA)\s+([+-]?\d+(?:\.\d+)?|NA)\s+(\d+|NA)\s+(\d+|NA)\s+"
        r"([+-]?\d+(?:\.\d+)?|NA)\s+([+-]?\d+(?:\.\d+)?|NA)\s+(\d+|NA)\s+(\d+|NA)\s+"
        r"([+-]?\d+(?:\.\d+)?|NA)\s+([+-]?\d+(?:\.\d+)?|NA)",
        text,
        re.S,
    )
    if m:
        def fval(s):
            return None if s == "NA" else float(s)
        def ival(s):
            return None if s == "NA" else int(s)

        info["wns"] = fval(m.group(1))
        info["tns"] = fval(m.group(2))
        info["failing_setup"] = ival(m.group(3))
        info["total_setup"] = ival(m.group(4))
        info["whs"] = fval(m.group(5))
        info["ths"] = fval(m.group(6))
        info["wpws"] = fval(m.group(9))
        info["tpws"] = fval(m.group(10))
    return info


def parse_utilization(text: str) -> list[tuple[str, str, str, str]]:
    """Extract key resource rows (Site Type, Used, Available, Util%)."""
    wanted = [
        "CLB LUTs",
        "CLB LUTs*",
        "Slice LUTs",
        "Slice LUTs*",
        "LUT as Logic",
        "LUT as Memory",
        "CLB Registers",
        "Slice Registers",
        "CARRY8",
        "CARRY4",
        "F7 Muxes",
        "F8 Muxes",
        "Block RAM Tile",
        "RAMB36/FIFO*",
        "RAMB36/FIFO",
        "RAMB18",
        "URAM",
        "DSPs",
    ]
    rows = []
    seen = set()
    if not text:
        return rows

    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) < 5:
            continue
        site = parts[0]
        if site in wanted and site not in seen:
            # Vivado table columns: Site Type | Used | Fixed | Prohibited | Available | Util%
            # Older/7-series tables: Site Type | Used | Fixed | Available | Util%
            used = parts[1]
            avail = parts[-2]
            util = parts[-1]
            rows.append((site, used, avail, util))
            seen.add(site)
    return rows


def parse_power(text: str) -> dict:
    out = {}
    if not text:
        return out
    for key, pat in [
        ("total_w", r"\|\s*Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)\s*\|"),
        ("dynamic_w", r"\|\s*Dynamic \(W\)\s*\|\s*([0-9.]+)\s*\|"),
        ("static_w", r"\|\s*Device Static \(W\)\s*\|\s*([0-9.]+)\s*\|"),
    ]:
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(1))
    return out


def extract_hier_table(text: str, max_rows: int = 25) -> list[str]:
    if not text:
        return []
    lines = text.splitlines()
    table = []
    in_table = False
    for line in lines:
        if line.startswith("+---") and not in_table:
            in_table = True
            table.append(line)
            continue
        if in_table:
            if line.startswith("|") or line.startswith("+---"):
                table.append(line)
                if len(table) >= max_rows + 4:
                    break
            else:
                break
    return table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--hw", required=True)
    ap.add_argument("--top", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--clk-port", required=True)
    ap.add_argument("--period", type=float, required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--ooc", required=True)
    args = ap.parse_args()

    run_dir = pathlib.Path(args.run_dir)
    is_impl = args.stage != "synth" and (run_dir / "utilization.rpt").is_file()

    util_file = run_dir / ("utilization.rpt" if is_impl else "utilization_synth.rpt")
    hier_file = run_dir / ("utilization_hier.rpt" if is_impl else "utilization_hier_synth.rpt")
    timing_file = run_dir / ("timing_summary.rpt" if is_impl else "timing_summary_synth.rpt")
    power_file = run_dir / "power.rpt"

    timing = parse_timing_summary(read_text(timing_file))
    util_rows = parse_utilization(read_text(util_file))
    hier_lines = extract_hier_table(read_text(hier_file))
    power = parse_power(read_text(power_file))

    target_mhz = 1000.0 / args.period if args.period > 0 else 0.0
    eff_mhz = None
    if timing["wns"] is not None and (args.period - timing["wns"]) > 0:
        eff_mhz = 1000.0 / (args.period - timing["wns"])

    status = "N/A"
    if timing["wns"] is not None:
        if timing["wns"] >= 0 and (timing["whs"] is None or timing["whs"] >= 0):
            status = "MET"
        else:
            status = "VIOLATED"

    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md = [
        f"# `{args.top}` FPGA ({args.part}) report",
        "",
        f"- Generated: {now}",
        f"- Hardware: `{args.hw}`",
        f"- Top module: `{args.top}`",
        f"- Target part: `{args.part}`",
        f"- Stage: `{'post-route (impl)' if is_impl else 'post-synth'}`",
        f"- Mode: `{'out_of_context' if args.ooc == '1' else 'default'}`",
        f"- Clock: `{args.clk_port}` @ `{args.period:.3f} ns` (`{target_mhz:.1f} MHz`)",
        "",
        "## Timing summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Status | **{status}** |",
        f"| WNS (ns) | {timing['wns']:.3f} |" if timing["wns"] is not None else "| WNS (ns) | N/A |",
        f"| TNS (ns) | {timing['tns']:.3f} |" if timing["tns"] is not None else "| TNS (ns) | N/A |",
        f"| WHS (ns) | {timing['whs']:.3f} |" if timing["whs"] is not None else "| WHS (ns) | N/A |",
        f"| THS (ns) | {timing['ths']:.3f} |" if timing["ths"] is not None else "| THS (ns) | N/A |",
        f"| Setup failing / total endpoints | {timing['failing_setup']} / {timing['total_setup']} |"
        if timing["failing_setup"] is not None
        else "| Setup failing / total endpoints | N/A |",
        f"| **Effective Fmax (MHz)** | **{eff_mhz:.1f}** |"
        if eff_mhz is not None
        else "| **Effective Fmax (MHz)** | N/A |",
        "",
        "## Resource utilization",
        "",
        "| Resource | Used | Available | Util% |",
        "| --- | ---: | ---: | ---: |",
    ]
    if util_rows:
        for site, used, avail, util in util_rows:
            md.append(f"| {site} | {used} | {avail} | {util}% |")
    else:
        md.append("| *(no utilization data parsed)* | - | - | - |")

    if power:
        md += [
            "",
            "## Power estimate (post-route)",
            "",
            "| Metric | Value (W) |",
            "| --- | ---: |",
        ]
        if "total_w" in power:
            md.append(f"| Total On-Chip Power | {power['total_w']:.3f} |")
        if "dynamic_w" in power:
            md.append(f"| Dynamic | {power['dynamic_w']:.3f} |")
        if "static_w" in power:
            md.append(f"| Device Static | {power['static_w']:.3f} |")

    if hier_lines:
        md += [
            "",
            "## Hierarchical utilization (top modules)",
            "",
            "```text",
            *hier_lines,
            "```",
        ]

    md += [
        "",
        "## Raw report files",
        "",
        f"- `{util_file.name}`, `{hier_file.name}`, `{timing_file.name}`",
    ]
    if is_impl:
        md.append("- `timing_paths.rpt`, `clock_utilization.rpt`, `route_status.rpt`, `drc.rpt`, `power.rpt`, `vivado.log`")
    else:
        md.append("- `vivado.log`")

    out_md = run_dir / "report.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
