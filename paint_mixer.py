#!/usr/bin/env python3
"""
paint_mixer.py - suggest acrylic paint mixes (Michaels-style paints) for a hex color.

Usage:
    python paint_mixer.py "#FFFFFF"
    python paint_mixer.py 3A7D44 "#8B1A2B" --top 5
    python paint_mixer.py "#6FA8DC" --max-paints 4 --max-parts 10
    python paint_mixer.py --file hexes.txt        # one hex per line (optional "label, #hex")
    python paint_mixer.py                          # interactive mode

How it works:
    1. Every paint has an approximate "masstone" hex (how it looks straight from the tube)
       and a tinting strength (phthalo blue overpowers white; yellow oxide doesn't).
    2. Mixes are predicted with a simplified Kubelka-Munk model (the same idea real
       paint-mixing software uses), so blue + yellow goes green instead of gray.
    3. We brute-force every combination of up to N paints in whole "parts" and rank by
       perceptual color distance (CIELAB delta E). Lower delta E = closer match.

IMPORTANT: the hex values below are *estimates* of common tube colors. Brands differ,
so tweak PAINTS to match the exact tubes you buy (swatch them out, sample the color from
a photo, and paste in the hex). The output is a starting point - always test-mix.
"""

import argparse
import heapq
import itertools
import math
import sys
from dataclasses import dataclass
from functools import reduce
from pathlib import Path


@dataclass(frozen=True)
class Paint:
    name: str
    hex_code: str  # approximate masstone (straight from the tube)
    strength: float  # relative mixing weight (1.0 = typical; white is high because it scatters light strongly)


PAINTS = [
    # --- Tubes (Liquitex Basics unless noted) ---
    Paint("Titanium White", "#F5F5F2", 5.0),
    Paint("Mars Black (Artist's Loft)", "#1C1C1C", 2.0),
    Paint("Cadmium Red Medium Hue", "#D9231E", 1.0),
    Paint("Cadmium Orange Hue", "#F25A1E", 1.0),
    Paint("Alizarin Crimson Hue", "#8A1C3C", 1.5),
    Paint("Prussian Blue Hue", "#14284B", 2.5),
    # --- Artist's Loft color set (metallics left out - hex mixing can't reproduce shimmer) ---
    Paint("Lemon Yellow", "#F5E11C", 1.0),
    Paint("Cadmium Yellow", "#FFC20E", 1.0),
    Paint("Deep Yellow", "#F2A900", 1.0),
    Paint("Yellow Ochre", "#C68E17", 0.8),
    Paint("Orange Red", "#F0481E", 1.0),
    Paint("Vermilion", "#E34234", 1.0),
    Paint("Scarlet", "#E02525", 1.0),
    Paint("Crimson Red", "#B01030", 1.2),
    Paint("Magenta", "#C2185B", 1.5),
    Paint("Light Green", "#6DBE45", 1.0),
    Paint("Sap Green", "#3F6B2A", 1.0),
    Paint("Hooker's Green", "#2F5D34", 1.5),
    Paint("Viridian", "#1B6B54", 1.5),
    Paint("Phthalo Green", "#0B5B45", 3.0),
    Paint("Sky Blue", "#6BB6E8", 1.0),
    Paint("Cerulean Blue", "#2A8FC4", 1.0),
    Paint("Cobalt Blue", "#2E5FA8", 1.0),
    Paint("Ultramarine Blue", "#1F2F8F", 1.5),
    Paint("Phthalo Blue", "#0D2B5E", 3.0),
    Paint("Pale Purple", "#B9A4D4", 1.0),
    Paint("Purple", "#6A3C93", 1.5),
    Paint("Burnt Sienna", "#7A3B1D", 0.8),
    Paint("Burnt Umber", "#3E2A1E", 1.0),
    Paint("Payne's Grey", "#3A4452", 1.5),
    Paint("Lamp Black", "#1A1A1A", 2.0),
]


# ----------------------------------------------------------------------------
# Color math
# ----------------------------------------------------------------------------


def hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    cleaned = hex_code.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        raise ValueError(f"Not a valid hex color: {hex_code!r}")
    return tuple(int(cleaned[i : i + 2], 16) for i in (0, 2, 4))


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def srgb_to_linear(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def linear_to_srgb(channel: float) -> float:
    channel = min(max(channel, 0.0), 1.0)
    return (
        12.92 * channel
        if channel <= 0.0031308
        else 1.055 * channel ** (1 / 2.4) - 0.055
    )


def rgb_to_linear_triplet(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    return tuple(srgb_to_linear(c / 255) for c in rgb)


def linear_triplet_to_rgb(lin: tuple[float, float, float]) -> tuple[int, int, int]:
    return tuple(round(linear_to_srgb(c) * 255) for c in lin)


def lab_pivot(t: float) -> float:
    return t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116


def linear_to_lab(r: float, g: float, b: float) -> tuple[float, float, float]:
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    fx, fy, fz = lab_pivot(x), lab_pivot(y), lab_pivot(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    return linear_to_lab(*rgb_to_linear_triplet(rgb))


def delta_e(
    lab_a: tuple[float, float, float], lab_b: tuple[float, float, float]
) -> float:
    return math.dist(lab_a, lab_b)


# ----------------------------------------------------------------------------
# Paint mixing model (simplified Kubelka-Munk, per RGB channel)
# ----------------------------------------------------------------------------


def reflectance_to_ks(reflectance: float) -> float:
    reflectance = min(max(reflectance, 0.01), 0.99)
    return (1 - reflectance) ** 2 / (2 * reflectance)


def ks_to_reflectance(ks: float) -> float:
    return 1 + ks - math.sqrt(ks * ks + 2 * ks)


def precompute_paint_data(paints: list[Paint]) -> list[dict]:
    data = []
    for paint in paints:
        linear = rgb_to_linear_triplet(hex_to_rgb(paint.hex_code))
        data.append(
            {
                "paint": paint,
                "ks": tuple(reflectance_to_ks(c) for c in linear),
                "strength": paint.strength,
            }
        )
    return data


def mix_paints_linear(
    paint_data: list[dict], parts: tuple[int, ...]
) -> tuple[float, float, float]:
    """Predict the linear-RGB reflectance of mixing paints by integer parts (volume ratio)."""
    total_weight = 0.0
    ks_sums = [0.0, 0.0, 0.0]
    for part, item in zip(parts, paint_data):
        weight = part * item["strength"]
        total_weight += weight
        ks_red, ks_green, ks_blue = item["ks"]
        ks_sums[0] += weight * ks_red
        ks_sums[1] += weight * ks_green
        ks_sums[2] += weight * ks_blue
    return tuple(ks_to_reflectance(total / total_weight) for total in ks_sums)


def mix_paints(paint_data: list[dict], parts: tuple[int, ...]) -> tuple[int, int, int]:
    """Same as mix_paints_linear, but returns display-ready sRGB."""
    return linear_triplet_to_rgb(mix_paints_linear(paint_data, parts))


# ----------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------


def compositions(total_max: int, count: int):
    """Yield every tuple of `count` positive ints whose sum is <= total_max."""

    def recurse(remaining_slots: int, remaining_total: int):
        if remaining_slots == 1:
            for value in range(1, remaining_total + 1):
                yield (value,)
            return
        for value in range(1, remaining_total - remaining_slots + 2):
            for rest in recurse(remaining_slots - 1, remaining_total - value):
                yield (value,) + rest

    yield from recurse(count, total_max)


def find_mixes(
    target_hex: str,
    paints: list[Paint],
    max_paints: int,
    max_parts: int,
    top_n: int,
    complexity_penalty: float = 1.5,
):
    target_lab = rgb_to_lab(hex_to_rgb(target_hex))
    paint_data = precompute_paint_data(paints)
    best_heap: list = []  # max-heap (via negated score) holding the best top_n so far
    counter = itertools.count()

    for paint_count in range(1, max_paints + 1):
        # (2, 2) is just (1, 1) - keep only recipes that can't be reduced
        part_options = [
            parts
            for parts in compositions(max_parts, paint_count)
            if reduce(math.gcd, parts) == 1
        ]
        for paint_indexes in itertools.combinations(range(len(paints)), paint_count):
            combo_data = [paint_data[index] for index in paint_indexes]
            for parts in part_options:
                error = delta_e(
                    target_lab, linear_to_lab(*mix_paints_linear(combo_data, parts))
                )
                # Nudge toward simpler recipes when matches are nearly tied.
                score = (
                    error + complexity_penalty * (paint_count - 1) + 0.05 * sum(parts)
                )
                entry = (-score, next(counter), error, paint_indexes, parts)
                if len(best_heap) < top_n:
                    heapq.heappush(best_heap, entry)
                elif entry > best_heap[0]:
                    heapq.heapreplace(best_heap, entry)

    results = []
    for negative_score, _, error, paint_indexes, parts in sorted(
        best_heap, reverse=True
    ):
        paint_combo = tuple(paints[index] for index in paint_indexes)
        predicted_rgb = mix_paints(
            [paint_data[index] for index in paint_indexes], parts
        )
        results.append((-negative_score, error, paint_combo, parts, predicted_rgb))
    return results


def describe_quality(error: float) -> str:
    if error < 2:
        return "essentially identical"
    if error < 5:
        return "very close"
    if error < 10:
        return "close"
    if error < 20:
        return "noticeable difference - adjust by eye"
    return "rough starting point only"


def print_results(target_hex: str, results: list, label: str = "") -> None:
    _, _, paint_combo, parts, _ = results[0]
    total = sum(parts)
    by_parts = None
    # by_parts = " + ".join(
    #     f"{part} part{'s' if part > 1 else ''} {paint.name}"
    #     for part, paint in zip(parts, paint_combo)
    # )
    by_percent = ", ".join(
        f"{100 * part / total:.0f}% {paint.name}"
        for part, paint in zip(parts, paint_combo)
    )
    prefix = f"{label}: " if label else ""
    print(f"{prefix}{rgb_to_hex(hex_to_rgb(target_hex))} -> {by_parts}")
    print(f"{by_percent}")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def read_hex_file(path: str) -> list[tuple[str, str]]:
    entries = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            if "," in line:
                label, hex_code = (piece.strip() for piece in line.rsplit(",", 1))
            else:
                label, hex_code = "", line
            entries.append((label, hex_code))
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Suggest acrylic paint mixes for a hex color."
    )
    parser.add_argument(
        "hex_codes", nargs="*", help="one or more hex colors, e.g. '#3A7D44'"
    )
    parser.add_argument(
        "--file", help="text file with one hex per line (optionally 'label, #hex')"
    )
    parser.add_argument(
        "--top", type=int, default=3, help="recipes to show per color (default 3)"
    )
    parser.add_argument(
        "--max-paints",
        type=int,
        default=3,
        choices=[1, 2, 3, 4],
        help="max paints per mix (default 3)",
    )
    parser.add_argument(
        "--max-parts",
        type=int,
        default=12,
        help="max total parts in a recipe (default 12; lower = simpler)",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="paint names (or fragments) to leave out, e.g. --exclude cadmium",
    )
    args = parser.parse_args()

    available = [
        paint
        for paint in PAINTS
        if not any(term.lower() in paint.name.lower() for term in args.exclude)
    ]

    jobs: list[tuple[str, str]] = [("", code) for code in args.hex_codes]
    if args.file:
        file_path = Path(args.file)
        if not file_path.is_absolute():
            working_directory_path = Path.cwd() / file_path
            script_directory_path = Path(__file__).resolve().parent / file_path
            file_path = (
                working_directory_path
                if working_directory_path.is_file()
                else script_directory_path
            )
        try:
            file_jobs = read_hex_file(str(file_path))
        except FileNotFoundError:
            parser.error(f"file not found: {str(file_path)!r}")
        except OSError as error:
            parser.error(f"could not read file {str(file_path)!r}: {error}")
        if not file_jobs:
            parser.error(
                f"no hex colors found in {str(file_path)!r} "
                "(file is empty or contains only blank lines/comments)"
            )
        jobs.extend(file_jobs)

    def run(label: str, hex_code: str) -> None:
        try:
            results = find_mixes(
                hex_code, available, args.max_paints, args.max_parts, 1
            )
        except ValueError as error:
            print(error)
            return
        print_results(hex_code, results, label)

    if jobs:
        for label, hex_code in jobs:
            run(label, hex_code)
        return

    print("Enter a hex color (e.g. #FFFFFF), or blank to quit.")
    while True:
        try:
            raw = input("hex> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            break
        run("", raw)


if __name__ == "__main__":
    sys.exit(main())
