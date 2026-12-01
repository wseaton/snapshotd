#!/usr/bin/env python3
"""Write peer-pull.svg: cross-node 5.7 GB checkpoint pull time and throughput across transport modes.

Measured between two 8x H200 ConnectX-7 nodes in the same InfiniBand leaf group for a Qwen3-8B TP=1
checkpoint (5.7 GB, AES-256-GCM encrypted in transit).
"""
import argparse
import os

GRAY, VIOLET, AQUA = "#b9b8b2", "#7a5cd6", "#1baf7a"

ROWS = [
    ("TCP (UCX_TLS=tcp,cuda_copy)", 4.95, "4.95 s  (9.2 Gbit/s)", GRAY),
    ("InfiniBand, lazy RDMA lane init", 4.01, "4.01 s  (11.4 Gbit/s)", VIOLET),
    ("InfiniBand, prewarmed lanes + pipelined RDMA", 2.19, "2.19 s  (20.8 Gbit/s)", AQUA),
]

W, LEFT, RIGHT, ROW = 760, 0, 150, 46
SCALE = (W - LEFT - RIGHT) / 5.15

parts, y = [], 12
for label, seconds, annotation, color in ROWS:
    parts.append(f'<text x="0" y="{y + 12}" class="label">{label}</text>')
    width = seconds * SCALE
    parts.append(f'<rect x="{LEFT:.1f}" y="{y + 18}" width="{width - 1.5:.1f}" height="16" rx="4" fill="{color}"/>')
    parts.append(f'<text x="{LEFT + width + 6:.1f}" y="{y + 31}" class="value">{annotation}</text>')
    y += ROW

height = y + 4
svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" role="img" aria-label="Cross-node 5.7 GB checkpoint pull time and throughput">
<style>
text {{ font: 13px -apple-system, system-ui, "Segoe UI", sans-serif; fill: #0b0b0b; }}
.muted, .label {{ fill: #6f6e69; font-size: 12.5px; }} .value {{ font-weight: 650; }}
@media (prefers-color-scheme: dark) {{ text {{ fill: #f0efec; }} .muted, .label {{ fill: #a3a29b; }} }}
</style>
{chr(10).join(parts)}
</svg>
"""

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--out",
    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "peer-pull.svg"),
    help="Output SVG path",
)
args = parser.parse_args()
with open(args.out, "w") as handle:
    handle.write(svg)
