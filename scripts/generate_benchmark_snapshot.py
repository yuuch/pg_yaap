#!/usr/bin/env python3
"""Render the README's light and dark benchmark cards from recorded timings."""
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/data/tpch-sf100-aliyun-ecs.json"
THEMES = {
    "light": dict(bg="#FFFFFF", panel="#F6F8FA", border="#D8DEE4", text="#1F2328", muted="#59636E", accent="#087F5B", yaap="#14966E", duckdb="#8C959F", track="#E7EBEF"),
    "dark": dict(bg="#0D1117", panel="#161B22", border="#30363D", text="#E6EDF3", muted="#9DA7B3", accent="#5DD6A8", yaap="#3FBF91", duckdb="#737E8A", track="#30363D"),
}



def stats(data, mode):
    times = data["query_times_ms"]
    yaap, duckdb = times[mode + "_yaap"], times[mode + "_duckdb"]
    if len(yaap) != 22 or len(duckdb) != 22 or any(v <= 0 for v in yaap + duckdb):
        raise ValueError("Expected 22 positive query timings per engine")
    y, d = sum(yaap) / 1000, sum(duckdb) / 1000
    geometric = math.exp(sum(math.log(b / a) for a, b in zip(yaap, duckdb)) / len(yaap))
    return y, d, geometric


def render(data, theme):
    c = THEMES[theme]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="300" viewBox="0 0 840 300" role="img" aria-labelledby="title description">',
           '<title id="title">pg_yaap benchmark snapshot</title>',
           '<desc id="description">TPC-H SF100 warm and cold query-suite comparison on native PostgreSQL heap tables; all 22 queries completed by both engines.</desc>',
           '<g font-family="system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">']
    def rect(x, y, w, h, fill, radius=0, stroke=None):
        border = f' stroke="{stroke}"' if stroke else ''
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"{border}/>')
    def text(x, y, value, size=14, color=None, weight=400, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color or c["text"]}" text-anchor="{anchor}">{escape(str(value))}</text>')
    def panel(x, title, mode):
        y, w = 122, 392
        yaap, duckdb, _ = stats(data, mode)
        rect(x, y, w, 145, c['panel'], 12, c['border'])
        text(x+16, y+26, title, 16, weight=600)
        text(x+w-16, y+31, f'{duckdb/yaap:.2f}×', 29, c['accent'], 700, 'end')
        for i, (label, key, value) in enumerate((('pg_yaap', 'yaap', yaap), ('pg_duckdb', 'duckdb', duckdb))):
            ry = y + 59 + i * 42
            text(x+16, ry, label, 13, weight=600)
            text(x+w-16, ry, f'{value:,.2f}s', 13, anchor='end')
            rect(x+16, ry+7, w-32, 10, c['track'], 3)
            rect(x+16, ry+8, round((w-32)*value/max(yaap, duckdb), 3), 10, c[key], 3)
    rect(0.5, 0.5, 839, 299, c['bg'], 14, c['border'])
    text(420, 28, 'TPC-H SF100 · Native PostgreSQL Heap', 15, c['muted'], 600, 'middle')
    text(420, 79, f'{stats(data, "warm")[0]:.2f} seconds', 48, c['accent'], 700, 'middle')
    text(420, 105, '22/22 queries completed by both engines · Aliyun ECS', 13, c['muted'], anchor='middle')
    panel(20, 'Warm-cache run', 'warm')
    panel(428, 'Cold-start run', 'cold')
    text(420, 286, 'Lower query time is better · Project-run benchmarks', 11, c['muted'], anchor='middle')
    out.extend(['</g>', '</svg>'])
    return '\n'.join(out) + '\n'


def main():
    data = json.loads(DATA.read_text(encoding='utf-8'))
    for mode in ('warm', 'cold'):
        y, d, geometric = stats(data, mode)
        print(f'{mode}: YAAP={y:.5f}s DuckDB={d:.5f}s speedup={d/y:.2f}x geomean={geometric:.2f}x')
    for theme in THEMES:
        path = ROOT / 'imgs' / f'benchmark_snapshot_{theme}.svg'
        path.write_text(render(data, theme), encoding='utf-8')
        print(f'Generated {path}')


if __name__ == '__main__':
    main()
