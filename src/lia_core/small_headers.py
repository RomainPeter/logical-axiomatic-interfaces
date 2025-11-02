# -*- coding: utf-8 -*-
"""
Compact one-line headers for CLI sections.
Colors use ANSI 256; output is plain text and safe for tqdm.
"""

ORANGE = 208  # ANSI 256-color (orange)
BERRY  = 201  # fuchsia for GESTURE
VIOLET = 99   # violet for LEVER
BOLD   = "\033[1m"
FAINT  = "\033[2m"
RESET  = "\033[0m"

def col256(n: int) -> str:
    return f"\033[38;5;{n}m"


def generate_small_header_lines(title: str, shape_lines: list[str], use_color: bool = True) -> list[str]:
    # title, e.g., "GESTURE"
    # shape_lines: ASCII shape lines (kept for compatibility)
    color = (BOLD + col256(ORANGE)) if use_color else ""
    faint = (FAINT + col256(ORANGE)) if use_color else ""
    reset = RESET if use_color else ""

    base_indent = len(title) + 2
    width = max(len(s.rstrip()) for s in shape_lines) if shape_lines else 0

    if not shape_lines:
        return [f"{color}{title}{reset}"]

    # First line: title + first shape line
    first = shape_lines[0].rstrip()
    lines: list[str] = [f"{color}{title}{reset}  {color}{first}{reset} {faint}''{reset}"]

    # Next lines: shape with indentation
    for line in shape_lines[1:]:
        line = line.rstrip()
        lines.append(" " * base_indent + f"{color}{line}{reset} {faint}''{reset}")

    # Ground shadow (dots), slightly offset
    if width > 0:
        lines.append(" " * (base_indent + 1) + f"{faint}{'.' * (width + 1)}{reset}")
    lines.append("")  # séparation visuelle
    return lines


def print_small_header(title: str, shape_lines: list[str], use_color: bool = True) -> None:
    for ln in generate_small_header_lines(title, shape_lines, use_color):
        print(ln)


def print_header_gesture(use_color: bool = True) -> None:
    # Motif "T" en lignes: top = "  __", base = "_____"
    shape = [
        "  __",
        "_____",
    ]
    print_small_header("GESTURE", shape, use_color=use_color)


def print_header_lever(use_color: bool = True) -> None:
    # Motif "Z" en lignes: top = "__", base décalée = "  __"
    shape = [
        "__",
        "  __",
    ]
    print_small_header("LEVER", shape, use_color=use_color)


def get_header_lines_gesture(use_color: bool = True) -> list[str]:
    # Kept for compatibility; prefer line_gesture()
    return [line_gesture(use_color), ""]


def get_header_lines_lever(use_color: bool = True) -> list[str]:
    # Kept for compatibility; prefer line_lever()
    return [line_lever(use_color), ""]


def line_gesture(use_color: bool = True) -> str:
    prefix = col256(BERRY) if use_color else ""
    reset  = RESET if use_color else ""
    return f"{prefix}⬢⬢⬢{reset} GESTURE"


def line_lever(use_color: bool = True) -> str:
    prefix = col256(VIOLET) if use_color else ""
    reset  = RESET if use_color else ""
    return f"{prefix}⬢⬢⬢{reset} LEVER"


if __name__ == "__main__":
    print_header_gesture()
    print_header_lever()



