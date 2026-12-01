#!/usr/bin/env python3
"""Write daemon-bringup.svg: seconds to bring up a Qwen3-8B TP=1 replica under snapshotd.

Default numbers are from a live scrape of /metrics on two H200 ConnectX-7 nodes (5.7 GB checkpoint,
weights reloaded from the model volume). Pass --source and --target with Prometheus /metrics files
from a capture node and a peer-restore node to regenerate from a new run.
"""
import argparse
import os
import re

GRAY, VIOLET, AQUA, ORANGE = "#b9b8b2", "#7a5cd6", "#1baf7a", "#eb6834"

# Measured on coreweave-waldorf (gf49e9c -> gf41fb2), sha-fdaf5fd, Qwen3-8B TP=1 (5.7 GB).
# Matches the Prometheus /metrics histogram averages from that run.
DEFAULT_METRICS = {
    "cold_boot": 49.079,
    "same_criu_cuda": 2.307,  # restore avg (5.066) - vllm_restore avg (2.759)
    "same_vllm": 2.759,
    "cross_pull": 2.222,
    "cross_criu_cuda": 4.946,  # restore (7.931) - vllm_restore (2.984)
    "cross_vllm": 2.984,
}


def parse_prom(path):
    """Extract sum/count pairs from Prometheus histogram text."""
    sums, counts = {}, {}
    pat = re.compile(r'^(\w+)_(sum|count)\{(\w+)="([^"]+)"\}\s+([0-9.eE+-]+)$')
    with open(path) as handle:
        for line in handle:
            m = pat.match(line.strip())
            if not m:
                continue
            metric, kind, _label, key, val = m.groups()
            target = sums if kind == "sum" else counts
            target[(metric, key)] = float(val)
    return {k: sums[k] / counts[k] for k in sums if counts.get(k, 0) > 0}


def from_scrapes(source_path, target_path):
    src = parse_prom(source_path)
    dst = parse_prom(target_path)
    cold = src.get(("snapshotd_step_seconds", "cold_boot"), DEFAULT_METRICS["cold_boot"])
    same_restore = src.get(("snapshotd_step_seconds", "restore"), 4.97)
    same_vllm = src.get(("snapshotd_phase_seconds", "vllm_restore"), DEFAULT_METRICS["same_vllm"])
    same_criu_cuda = max(0.05, same_restore - same_vllm)

    cross_pull = dst.get(("snapshotd_step_seconds", "pull"), DEFAULT_METRICS["cross_pull"])
    cross_restore = dst.get(("snapshotd_step_seconds", "restore"), 7.93)
    cross_vllm = dst.get(("snapshotd_phase_seconds", "vllm_restore"), DEFAULT_METRICS["cross_vllm"])
    cross_criu_cuda = max(0.05, cross_restore - cross_vllm)

    return {
        "cold_boot": cold,
        "same_criu_cuda": same_criu_cuda,
        "same_vllm": same_vllm,
        "cross_pull": cross_pull,
        "cross_criu_cuda": cross_criu_cuda,
        "cross_vllm": cross_vllm,
    }


def render(m):
    rows = [
        ("Cold boot (first replica, warm compile cache)", [(m["cold_boot"], GRAY)]),
        (
            "Cross-node restore (InfiniBand peer pull, GPU remapped)",
            [(m["cross_pull"], VIOLET), (m["cross_criu_cuda"], AQUA), (m["cross_vllm"], ORANGE)],
        ),
        (
            "Same-node restore (local store, GPU remapped)",
            [(m["same_criu_cuda"], AQUA), (m["same_vllm"], ORANGE)],
        ),
    ]
    legend = [
        (GRAY, "cold boot"),
        (VIOLET, "IB peer pull (5.7 GB)"),
        (AQUA, "CRIU, CUDA and GPU remap"),
        (ORANGE, "vLLM weight reload"),
    ]
    w, left, right, row_h = 760, 0, 74, 46
    max_val = max(sum(v for v, _ in segs) for _, segs in rows) * 1.03
    scale = (w - left - right) / max_val

    parts, y = [], 26
    x = 0.0
    for color, label in legend:
        parts.append(f'<rect x="{x:.1f}" y="{y - 10}" width="12" height="12" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{x + 18:.1f}" y="{y}" class="muted">{label}</text>')
        x += 18 + 7.2 * len(label) + 20
    y += 22
    for label, segments in rows:
        parts.append(f'<text x="0" y="{y + 12}" class="label">{label}</text>')
        x = float(left)
        for value, color in segments:
            width = max(4.0, value * scale)
            parts.append(
                f'<rect x="{x:.1f}" y="{y + 18}" width="{width - 1.5:.1f}" height="16" rx="4" fill="{color}"/>'
            )
            x += width
        total = sum(v for v, _ in segments)
        parts.append(f'<text x="{x + 6:.1f}" y="{y + 31}" class="value">{total:.1f} s</text>')
        y += row_h
    height = y + 4
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {height}" width="{w}" height="{height}" '
        f'role="img" aria-label="Seconds to bring up a Qwen3-8B TP=1 replica under snapshotd">\n'
        "<style>\n"
        'text { font: 13px -apple-system, system-ui, "Segoe UI", sans-serif; fill: #0b0b0b; }\n'
        ".muted, .label { fill: #6f6e69; font-size: 12.5px; } .value { font-weight: 650; }\n"
        "@media (prefers-color-scheme: dark) { text { fill: #f0efec; } .muted, .label { fill: #a3a29b; } }\n"
        "</style>\n"
        f"{chr(10).join(parts)}\n"
        "</svg>\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Prometheus /metrics scrape from the capture node")
    parser.add_argument("--target", help="Prometheus /metrics scrape from the peer-restore node")
    parser.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "daemon-bringup.svg"),
        help="Output SVG path",
    )
    args = parser.parse_args()
    metrics = from_scrapes(args.source, args.target) if (args.source and args.target) else DEFAULT_METRICS
    with open(args.out, "w") as handle:
        handle.write(render(metrics))


if __name__ == "__main__":
    main()
