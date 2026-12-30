"""Pure-Python safe SVG architecture and flow diagram generators (no JS/CDNs)."""

from __future__ import annotations

import html
from typing import Any

from repopilot.ui.theme import get_palette


def _clip(text: str, limit: int = 24) -> str:
    if len(text) <= limit:
        return text
    if "/" in text:
        return "…" + text[-(limit - 1) :]
    return text[: limit - 1] + "…"


def build_architecture_svg(overview: dict[str, Any], *, theme_mode: str = "light") -> str:
    """Render a clean grouped SVG architecture map from real analyzed Python modules."""
    p = get_palette(theme_mode)
    modules: list[dict[str, Any]] = list(overview.get("modules") or [])
    external_deps: list[str] = list(overview.get("external_deps") or [])

    if not modules:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 120" width="100%" '
            f'role="img" aria-label="Empty repository architecture">'
            f'<rect x="12" y="16" width="616" height="88" rx="12" fill="{p.card}" '
            f'stroke="{p.border}"/>'
            f'<text x="320" y="65" text-anchor="middle" fill="{p.muted}" '
            f'font-family="sans-serif" font-size="14">'
            f"No Python modules detected in this repository snapshot.</text></svg>"
        )

    # Group modules cleanly across architectural columns (up to 6 visible nodes + summary).
    shown = modules[:6]
    cols = min(3, max(1, len(shown)))
    rows = (len(shown) + cols - 1) // cols
    ext_shown = external_deps[:4]
    width = 960
    height = max(230, 86 * rows + (74 if ext_shown else 28))

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" style="min-width:680px;display:block;" '
        f'role="img" aria-label="Repository module architecture diagram">',
    ]

    col_width = (width - 80) // cols
    positions: dict[str, tuple[float, float]] = {}

    for idx, mod in enumerate(shown):
        r = idx // cols
        c = idx % cols
        bx = 40 + c * col_width + (col_width - 250) / 2
        by = 28 + r * 86
        file_path = str(mod.get("file_path", "module.py"))
        mod_name = str(mod.get("module_name", file_path))
        classes = len(mod.get("classes") or [])
        funcs = len(mod.get("functions") or [])
        is_core = idx == 0

        stroke = "#937BFF" if is_core else p.border
        tile_fill = "#6245DD" if is_core else p.soft
        tile_fg = "#FFFFFF" if is_core else p.accent
        positions[mod_name] = (bx + 125, by + 32)

        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="250" height="64" rx="10" '
            f'fill="{p.card}" stroke="{stroke}" stroke-width="1.5"/>'
        )
        parts.append(
            f'<rect x="{bx + 12:.1f}" y="{by + 14:.1f}" width="36" height="36" rx="8" '
            f'fill="{tile_fill}"/>'
        )
        parts.append(
            f'<text x="{bx + 30:.1f}" y="{by + 37:.1f}" text-anchor="middle" '
            f'fill="{tile_fg}" font-family="ui-monospace,Menlo,monospace" '
            f'font-size="13" font-weight="700">.py</text>'
        )
        parts.append(
            f'<text x="{bx + 58:.1f}" y="{by + 29:.1f}" fill="{p.ink}" '
            f'font-family="sans-serif" font-size="13" font-weight="600">'
            f"{html.escape(_clip(file_path, 25))}</text>"
        )
        parts.append(
            f'<text x="{bx + 58:.1f}" y="{by + 48:.1f}" fill="{p.muted}" '
            f'font-family="sans-serif" font-size="11.5">'
            f"{classes} classes · {funcs} funcs</text>"
        )

    # Connect internal import edges between displayed modules cleanly
    edge_lines: list[str] = []
    for mod in shown:
        src_name = str(mod.get("module_name", ""))
        if src_name not in positions:
            continue
        sx, sy = positions[src_name]
        for imp in mod.get("internal_imports") or []:
            if imp in positions and imp != src_name:
                tx, ty = positions[imp]
                mid_x = (sx + tx) / 2
                edge_lines.append(
                    f'<path d="M {sx:.1f} {sy:.1f} Q {mid_x:.1f} {sy - 18:.1f} '
                    f'{tx:.1f} {ty:.1f}" fill="none" stroke="{p.accent}" '
                    f'stroke-opacity="0.45" stroke-width="1.5" stroke-dasharray="4 4"/>'
                )

    if ext_shown:
        ey = height - 48
        ew = 190
        gap = (width - 80 - len(ext_shown) * ew) / max(1, len(ext_shown))
        for idx, dep in enumerate(ext_shown):
            ex = 40 + idx * (ew + gap)
            parts.append(
                f'<rect x="{ex:.1f}" y="{ey:.1f}" width="{ew}" height="34" rx="17" '
                f'fill="{p.wash}" stroke="{p.border}"/>'
            )
            parts.append(
                f'<text x="{ex + ew / 2:.1f}" y="{ey + 21:.1f}" text-anchor="middle" '
                f'fill="{p.muted}" font-family="ui-monospace,Menlo,monospace" '
                f'font-size="11.5">ext: {html.escape(_clip(dep, 18))}</text>'
            )

    # Draw edges underneath node cards cleanly
    header, body = parts[0], parts[1:]
    return "".join([header, *edge_lines, *body, "</svg>"])


def build_flow_svg(overview: dict[str, Any], *, theme_mode: str = "light") -> str:
    """Render an execution flow SVG highlighting entrypoints and internal call path."""
    p = get_palette(theme_mode)
    modules: list[dict[str, Any]] = list(overview.get("modules") or [])
    if not modules:
        return build_architecture_svg(overview, theme_mode=theme_mode)

    entry_names = {"main.py", "app.py", "cli.py", "routes.py", "graph.py", "service.py"}
    ordered = sorted(
        modules,
        key=lambda m: (
            0 if any(str(m.get("file_path", "")).endswith(n) for n in entry_names) else 1,
            -int(m.get("line_count", 0)),
        ),
    )[:4]

    width = 960
    height = 170
    step_w = 190
    gap = 42
    start_x = 40
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" style="min-width:680px;display:block;" '
        f'role="img" aria-label="Repository execution flow diagram">'
    ]

    for idx, mod in enumerate(ordered):
        bx = start_x + idx * (step_w + gap)
        by = 48
        file_path = str(mod.get("file_path", ""))
        funcs = mod.get("functions") or []
        classes = mod.get("classes") or []
        primary_sym = funcs[0] if funcs else (classes[0] if classes else "module")
        stroke = "#6245DD" if idx == 0 else p.border

        parts.append(
            f'<rect x="{bx}" y="{by}" width="{step_w}" height="74" rx="10" '
            f'fill="{p.card}" stroke="{stroke}" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{bx + 14}" y="{by + 24}" fill="{p.accent}" '
            f'font-family="sans-serif" font-size="11" font-weight="700">'
            f"STAGE {idx + 1}</text>"
        )
        parts.append(
            f'<text x="{bx + 14}" y="{by + 44}" fill="{p.ink}" '
            f'font-family="sans-serif" font-size="13" font-weight="600">'
            f"{html.escape(_clip(file_path, 22))}</text>"
        )
        parts.append(
            f'<text x="{bx + 14}" y="{by + 62}" fill="{p.muted}" '
            f'font-family="ui-monospace,Menlo,monospace" font-size="11">'
            f"{html.escape(_clip(str(primary_sym), 22))}</text>"
        )

        if idx < len(ordered) - 1:
            ax1 = bx + step_w
            ax2 = ax1 + gap - 4
            ym = by + 37
            parts.append(
                f'<line x1="{ax1}" y1="{ym}" x2="{ax2}" y2="{ym}" '
                f'stroke="{p.accent}" stroke-width="1.8"/>'
                f'<polygon points="{ax2},{ym - 4} {ax2 + 6},{ym} {ax2},{ym + 4}" '
                f'fill="{p.accent}"/>'
            )

    parts.append("</svg>")
    return "".join(parts)
