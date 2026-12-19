#!/usr/bin/env python3
"""Summarize Vivado full-SoC FPGA reports (whole board + q1_soc_top core breakdown)."""

from __future__ import annotations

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


def parse_worst_path_timing(text: str) -> dict:
    """Parse worst setup slack & requirement from report_timing output."""
    out = {"slack": None, "requirement": None, "source": None, "dest": None}
    if not text:
        return out
    m_slack = re.search(r"Slack\s*\([^)]*\)\s*:\s*([+-]?\d+(?:\.\d+)?)ns", text)
    if m_slack:
        out["slack"] = float(m_slack.group(1))
    m_req = re.search(r"Requirement:\s*([0-9.]+)ns", text)
    if m_req:
        out["requirement"] = float(m_req.group(1))
    m_src = re.search(r"Source:\s*(\S+)", text)
    if m_src:
        out["source"] = m_src.group(1)
    m_dst = re.search(r"Destination:\s*(\S+)", text)
    if m_dst:
        out["dest"] = m_dst.group(1)
    return out


def parse_utilization(text: str) -> dict[str, tuple[int, int, str]]:
    """Return mapping of canonical Site Type -> (used, available, util_pct_str)."""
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
    rows: dict[str, tuple[int, int, str]] = {}
    if not text:
        return rows

    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) < 5:
            continue
        site = parts[0]
        if site in wanted:
            canon = site.rstrip("*")
            if canon in rows:
                continue
            try:
                used = int(float(parts[1]))
                avail = int(float(parts[-2]))
            except ValueError:
                continue
            util = parts[-1]
            rows[canon] = (used, avail, util)
    return rows


def parse_power(text: str) -> dict:
    out = {}
    if not text:
        return out
    for key, pat in [
        ("total_w", r"\|\s*Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)\s*\|"),
        ("dynamic_w", r"\|\s*Dynamic \(W\)\s*\|\s*([0-9.]+)\s*\|"),
        ("static_w", r"\|\s*Device Static \(W\)\s*\|\s*([0-9.]+)\s*\|"),
        ("ps_w", r"\|\s*PS8\s*\|\s*([0-9.]+)\s*\|"),
    ]:
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(1))
    return out


def extract_hier_table(text: str, max_rows: int = 30) -> list[str]:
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


def fmt_pct(used: int, avail: int) -> str:
    if avail <= 0:
        return "-"
    return f"{(100.0 * used / avail):.2f}%"


def fmt_float(val: float | None, digits: int = 3) -> str:
    return f"{val:.{digits}f}" if val is not None else "N/A"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--board", required=True)
    ap.add_argument("--hw", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--pl-freq-mhz", type=float, required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--gmem-addr-width", default="40")
    ap.add_argument("--gmem-data-width", default="64")
    ap.add_argument("--hp-port", default="hp0")
    ap.add_argument("--hp-data-width", default="")
    args = ap.parse_args()

    run_dir = pathlib.Path(args.run_dir)
    is_impl = args.stage != "synth" and (run_dir / "utilization.rpt").is_file()

    util_file = run_dir / ("utilization.rpt" if is_impl else "utilization_synth.rpt")
    hier_file = run_dir / ("utilization_hier.rpt" if is_impl else "utilization_hier_synth.rpt")
    npu_util_file = run_dir / ("utilization_npu.rpt" if is_impl else "utilization_npu_synth.rpt")
    npu_hier_file = run_dir / ("utilization_npu_hier.rpt" if is_impl else "utilization_npu_hier_synth.rpt")
    timing_file = run_dir / ("timing_summary.rpt" if is_impl else "timing_summary_synth.rpt")
    npu_timing_file = run_dir / ("timing_npu_paths.rpt" if is_impl else "timing_npu_paths_synth.rpt")
    power_file = run_dir / "power.rpt"

    timing = parse_timing_summary(read_text(timing_file))
    npu_timing = parse_worst_path_timing(read_text(npu_timing_file))
    soc_util = parse_utilization(read_text(util_file))
    npu_util = parse_utilization(read_text(npu_util_file))
    soc_hier = extract_hier_table(read_text(hier_file), max_rows=20)
    npu_hier = extract_hier_table(read_text(npu_hier_file), max_rows=30)
    power = parse_power(read_text(power_file))

    period_ns = 1000.0 / args.pl_freq_mhz if args.pl_freq_mhz > 0 else 10.0
    eff_mhz = None
    if timing["wns"] is not None and (period_ns - timing["wns"]) > 0:
        eff_mhz = 1000.0 / (period_ns - timing["wns"])

    npu_eff_mhz = None
    npu_req = npu_timing["requirement"] or period_ns
    if npu_timing["slack"] is not None and (npu_req - npu_timing["slack"]) > 0:
        npu_eff_mhz = 1000.0 / (npu_req - npu_timing["slack"])

    status = "N/A"
    if timing["wns"] is not None:
        if timing["wns"] >= 0 and (timing["whs"] is None or timing["whs"] >= 0):
            status = "MET"
        else:
            status = "VIOLATED"

    bit_files = sorted(run_dir.glob("*.bit"))
    bitbin_files = sorted(run_dir.glob("*.bit.bin"))
    xsa_files = sorted(run_dir.glob("*.xsa"))

    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stage_label = {
        "synth": "post-synth",
        "impl": "post-route (impl)",
        "bit": "post-route + bitstream",
    }.get(args.stage, args.stage)

    hp_intf = f"S_AXI_{args.hp_port.upper()}_FPD"
    hp_dw = args.hp_data_width or args.gmem_data_width
    md = [
        f"# Q1-NPU `{args.hw}` FPGA SoC Report (`{args.board}` / `{args.part}`)",
        "",
        f"- Generated: {now}",
        f"- Board: `{args.board}`",
        f"- Hardware RTL: `{args.hw}` (`q1_soc_top`)",
        f"- Target part: `{args.part}`",
        f"- Stage: `{stage_label}`",
        f"- PL Clock (`pl_clk0`): `{args.pl_freq_mhz:.1f} MHz` (`{period_ns:.3f} ns`)",
        f"- AXI `m_axi_gmem`: `{args.gmem_addr_width}-bit` addr, `{args.gmem_data_width}-bit` data -> `{hp_intf}` (`{hp_dw}-bit`)",
        "- AXI `s_axi_control` mapping: `0xA000_0000` (64 KiB, 32-bit -> `M_AXI_HPM0_FPD`)",
    ]
    if bit_files or bitbin_files or xsa_files:
        arts = [f"`{p.name}`" for p in (*bit_files, *bitbin_files, *xsa_files)]
        md.append(f"- Artifacts: {', '.join(arts)}")

    npu_status = "N/A"
    if npu_timing["slack"] is not None:
        npu_status = "**MET**" if npu_timing["slack"] >= 0 else "**VIOLATED**"

    setup_ep = (
        f"{timing['failing_setup']} / {timing['total_setup']}"
        if timing["failing_setup"] is not None
        else "N/A"
    )

    md += [
        "",
        "## Timing summary",
        "",
        "| Metric | Whole SoC | `q1_soc_top` (internal) |",
        "| --- | ---: | ---: |",
        f"| Status | **{status}** | {npu_status} |",
        f"| WNS / Worst Slack (ns) | {fmt_float(timing['wns'])} | {fmt_float(npu_timing['slack'])} |",
        f"| TNS (ns) | {fmt_float(timing['tns'])} | - |",
        f"| WHS (ns) | {fmt_float(timing['whs'])} | - |",
        f"| THS (ns) | {fmt_float(timing['ths'])} | - |",
        f"| Setup failing / total endpoints | {setup_ep} | - |",
        f"| **Effective Fmax (MHz)** | **{fmt_float(eff_mhz, 1)}** | **{fmt_float(npu_eff_mhz, 1)}** |",
    ]
    if npu_timing["source"] and npu_timing["dest"]:
        md += [
            "",
            f"- Worst `q1_soc_top` path: `{npu_timing['source']}` -> `{npu_timing['dest']}`",
        ]

    md += [
        "",
        "## Resource utilization (Whole SoC vs `q1_soc_top`)",
        "",
    ]
    if soc_util and npu_util:
        md += [
            "| Resource | `q1_soc_top` | SoC Glue | Whole SoC | Available | NPU Util% | SoC Util% |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for site, (soc_u, avail, soc_pct) in soc_util.items():
            npu_u = npu_util[site][0] if site in npu_util else 0
            glue_u = max(0, soc_u - npu_u)
            md.append(
                f"| {site} | {npu_u} | {glue_u} | {soc_u} | {avail} | "
                f"{fmt_pct(npu_u, avail)} | {soc_pct}% |"
            )
    elif soc_util:
        md += [
            "| Resource | Whole SoC | Available | Util% |",
            "| --- | ---: | ---: | ---: |",
        ]
        for site, (soc_u, avail, soc_pct) in soc_util.items():
            md.append(f"| {site} | {soc_u} | {avail} | {soc_pct}% |")
    else:
        md += [
            "| Resource | Used | Available | Util% |",
            "| --- | ---: | ---: | ---: |",
            "| *(no utilization data parsed)* | - | - | - |",
        ]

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
        if "ps_w" in power:
            md.append(f"| PS8 (included in Dynamic) | {power['ps_w']:.3f} |")
        if "static_w" in power:
            md.append(f"| Device Static | {power['static_w']:.3f} |")

    if npu_hier:
        md += [
            "",
            "## `q1_soc_top` hierarchical utilization",
            "",
            "```text",
            *npu_hier,
            "```",
        ]

    if soc_hier:
        md += [
            "",
            "## Whole SoC hierarchical utilization (top levels)",
            "",
            "```text",
            *soc_hier,
            "```",
        ]

    md += [
        "",
        "## Raw report files",
        "",
        f"- Whole SoC: `{util_file.name}`, `{hier_file.name}`, `{timing_file.name}`",
        f"- Key module (`q1_soc_top`): `{npu_util_file.name}`, `{npu_hier_file.name}`, `{npu_timing_file.name}`",
    ]
    if is_impl:
        md.append(
            "- Post-route extras: `timing_paths.rpt`, `clock_utilization.rpt`, `route_status.rpt`, `drc.rpt`, `power.rpt`, `vivado.log`"
        )
    else:
        md.append("- Log: `vivado.log`")

    out_md = run_dir / "report.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
