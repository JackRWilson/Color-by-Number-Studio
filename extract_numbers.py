"""
Extract the printed numbers (and the paintable region each belongs to) from a
colour-by-number line-art template.

    python extract_numbers.py template.png            -> template_data.json + template_regions.png

Pipeline
  1. black = dark pixels (the border lines AND the printed digits)
  2. regions = connected white areas (4-connectivity, so 1px diagonal gaps don't leak)
  3. Digits that touch a border line are glued to the line network.  We delete only the
     black pixels sitting *between two different regions* (the true border lines),
     which frees almost every digit.
  4. Digit-sized blobs are classified by shape against exemplars (bootstrapped from the
     clean, isolated digits and checked against a rendered font).  Junk fails the match.
  5. Neighbouring digits are paired into numbers (1-19) and each number is attached to
     the region it sits in.
"""

import sys, json, base64, collections
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

MAX_NUMBER = 19
FONT_CANDIDATES = [
    "arialbd.ttf",
    "Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
FEATURE_SIZE = (28, 40)  # (width, height) every glyph is normalised to


# ---------------------------------------------------------------- loading
def load_black_mask(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            f"Could not find image file: {path}\n"
            f"  Resolved to: {path.resolve()}\n"
            f"  Current working directory: {Path.cwd()}"
        )
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit(
            f"Found {path}, but OpenCV could not read it as an image "
            f"(corrupt file, or unsupported format?)."
        )
    if raw.ndim == 3 and raw.shape[2] == 4:  # flatten transparency onto white
        alpha = raw[:, :, 3:4] / 255.0
        raw = (raw[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    gray = raw if raw.ndim == 2 else cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    return (gray < 128).astype(np.uint8), gray


# ---------------------------------------------------------------- glyph features
def glyph_features(mask):
    ys, xs = np.where(mask > 0)
    tight = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8)
    aspect = tight.shape[1] / tight.shape[0]
    small = (
        cv2.resize(tight * 255, FEATURE_SIZE, interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        / 255
    )
    return small, aspect


def load_font(size):
    for candidate in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    raise SystemExit("No Arial-like bold font found; edit FONT_CANDIDATES.")


def font_templates():
    font = load_font(120)
    out = []
    for digit in "023456789":  # '1' is handled by its aspect ratio
        canvas = Image.new("L", (200, 200), 0)
        ImageDraw.Draw(canvas).text((40, 20), digit, font=font, fill=255)
        out.append((digit, glyph_features(np.array(canvas) > 128)[0]))
    return out


FONT_TEMPLATES = None


def classify_with_font(mask):
    global FONT_TEMPLATES
    if FONT_TEMPLATES is None:
        FONT_TEMPLATES = font_templates()
    features, aspect = glyph_features(mask)
    if aspect < 0.48:
        return "1", 0.0
    score, digit = min((np.abs(features - t).mean(), d) for d, t in FONT_TEMPLATES)
    return digit, float(score)


# ---------------------------------------------------------------- main steps
def find_regions(black):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (1 - black).astype(np.uint8), connectivity=4
    )
    return count, labels, stats


def border_line_pixels(black, labels, stats):
    """black pixels that touch two different real regions within 2px = border lines"""
    area, w, h = stats[:, 4], stats[:, 2], stats[:, 3]
    is_digit_hole = (
        (area < 500) & (w <= 40) & (h <= 45)
    )  # tiny enclosed white bits inside 0/4/6/8/9
    real = (area >= 100) & ~is_digit_hole
    real[0] = False
    lab = np.where(real[labels], labels, 0).astype(np.float32)
    kernel = np.ones((5, 5), np.uint8)
    hi = cv2.dilate(lab, kernel)
    lo = cv2.erode(np.where(lab == 0, 1e7, lab).astype(np.float32), kernel)
    return (black > 0) & (hi != lo) & (lo < 1e7)


def digit_candidates(black, labels_black, stats_black, main_id, line_pixels):
    """Yield (mask_crop, x, y) for every digit-sized blob: isolated ones + ones freed from the lines."""
    height, width = black.shape
    out = []
    n = len(stats_black)
    isolated = [
        i
        for i in range(1, n)
        if i != main_id
        and stats_black[i, 3] <= 100
        and stats_black[i, 2] <= 100
        and stats_black[i, 4] < 4000
    ]

    # a closed outline drawn around a number contains that number -> not a digit
    def contains(a, c):
        x, y, w, h = stats_black[a, :4]
        X, Y, W, H = stats_black[c, :4]
        return X > x + 2 and Y > y + 2 and X + W < x + w - 2 and Y + H < y + h - 2

    outlines = {a for a in isolated for c in isolated if a != c and contains(a, c)}
    for i in isolated:
        if i in outlines:
            continue
        x, y, w, h = stats_black[i, :4]
        out.append(
            dict(
                x=int(x),
                y=int(y),
                mask=labels_black[y : y + h, x : x + w] == i,
                source="isolated",
            )
        )
    freed = black.copy()
    freed[line_pixels] = 0
    for c in out:  # clean isolated digits are already handled
        x, y = c["x"], c["y"]
        h, w = c["mask"].shape
        freed[y : y + h, x : x + w][c["mask"]] = 0
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(freed, connectivity=8)
    for i in range(1, n2):
        x, y, w, h, a = st2[i]
        if 17 <= h <= 100 and w <= 100 and 40 <= a < 4500:
            out.append(
                dict(
                    x=int(x),
                    y=int(y),
                    mask=lab2[y : y + h, x : x + w] == i,
                    source="freed",
                )
            )
    return out


def classify_candidates(cands):
    # 1) isolated glyphs are clean -> label with the font templates and keep as exemplars
    exemplars = []
    for c in cands:
        if c["source"] != "isolated":
            continue
        c["digit"], c["score"] = classify_with_font(c["mask"])
        c["ok"] = True
        feats, ar = glyph_features(c["mask"])
        if c["score"] < 0.2:
            exemplars.append((c["digit"], feats, ar))
    # 2) freed glyphs (possibly nicked by the line removal) -> nearest exemplar, junk rejected by distance
    for c in cands:
        if c["source"] != "freed":
            continue
        if c["mask"].sum() < 40:
            c["ok"] = False
            continue
        feats, ar = glyph_features(c["mask"])
        dist, digit = min(
            (np.abs(feats - f).mean() + 0.15 * abs(ar - a), d) for d, f, a in exemplars
        )
        c["digit"], c["score"], c["ok"] = digit, float(dist), dist < 0.13
    return [
        c
        for c in cands
        if c["ok"] and not (c["source"] == "isolated" and c["score"] > 0.2)
    ]


# ---------------------------------------------------------------- rescue pass: template search
class DigitSearch:
    """Slide scaled exemplar digits over the line-free image. Score = how much of the digit's core is
    black minus how much black lies where the digit should be white (tolerant to a touching line)."""

    def __init__(self, free_img, exemplars):
        self.img = free_img.astype(np.float32)
        self.by_digit = collections.defaultdict(list)
        for digit, mask in exemplars:
            self.by_digit[digit].append(mask.astype(np.uint8))
        self.cache = {}

    def template(self, digit, height):
        key = (digit, height)
        if key not in self.cache:
            options = [
                m
                for m in self.by_digit[digit]
                if abs(m.shape[0] - height) <= 0.25 * height
            ]
            if not options:
                self.cache[key] = None
            else:
                m = min(options, key=lambda m: abs(m.shape[0] - height))
                width = max(3, int(round(m.shape[1] * height / m.shape[0])))
                t = (
                    cv2.resize(
                        m.astype(np.float32),
                        (width, height),
                        interpolation=cv2.INTER_AREA,
                    )
                    > 0.5
                ).astype(np.uint8)
                core = cv2.erode(t, np.ones((3, 3), np.uint8))
                core = t if core.sum() < 5 else core
                k = 5 if height >= 40 else 3
                back = cv2.erode(1 - t, np.ones((k, k), np.uint8))
                self.cache[key] = (t, core.astype(np.float32), back.astype(np.float32))
        return self.cache[key]

    def best(self, box, digits, heights, accept=0.7):
        """box = (x0, y0, x1, y1) window; returns best dict(digit, score, x, y, w, h) or None"""
        x0, y0, x1, y1 = [int(v) for v in box]
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, self.img.shape[1]), min(y1, self.img.shape[0])
        crop = self.img[y0:y1, x0:x1]
        top = None
        for h in heights:
            for d in digits:
                t = self.template(d, h)
                if (
                    t is None
                    or t[0].shape[0] > crop.shape[0]
                    or t[0].shape[1] > crop.shape[1]
                ):
                    continue
                _, core, back = t
                rec = cv2.matchTemplate(crop, core, cv2.TM_CCORR) / core.sum()
                fp = cv2.matchTemplate(crop, back, cv2.TM_CCORR) / max(back.sum(), 1)
                score = rec - 2 * fp
                i = np.unravel_index(score.argmax(), score.shape)
                s = float(score[i]) + 0.0005 * h
                if top is None or s > top["score"]:
                    top = dict(
                        digit=d,
                        score=s,
                        x=x0 + int(i[1]),
                        y=y0 + int(i[0]),
                        w=t[0].shape[1],
                        h=h,
                    )
        return top if top and top["score"] >= accept else None


def rescue_numbers(numbers, glyphs, search, labels, stats, shape, region_of_box):
    """1) a lone '1' may be the first digit of 10-19 whose 2nd digit was fused to a line -> look right.
    2) regions with no number at all -> search around the region centre."""
    height, width = shape
    for n in numbers:
        if n["value"] != 1:
            continue
        h = n["y1"] - n["y0"]
        hit = search.best(
            (n["x1"] - 4, n["y0"] - 5, n["x1"] + int(1.15 * h) + 4, n["y1"] + 5),
            "0123456789",
            [h - 1, h, h + 1],
            accept=0.68,
        )
        if hit and abs(hit["y"] - n["y0"]) <= 5 and hit["x"] - n["x1"] < 0.7 * h:
            if region_of_box(hit) in (n["region"], 0):
                n["value"] = int("1" + hit["digit"])
                n["x1"] = hit["x"] + hit["w"]
                n["y1"] = max(n["y1"], hit["y"] + hit["h"])
                n["rescued"] = True
    return numbers


def search_empty_regions(
    numbers, search, labels, stats, region_value_ids, region_of_box
):
    """Regions where no digit blob survived: look near the region's centre (labels are placed at the
    point farthest from the borders), then anywhere inside the region."""
    added = []
    holes = set()  # white bits enclosed by a digit (inside 0/4/6/8/9)
    for n in numbers:
        for r in np.unique(labels[n["y0"] : n["y1"], n["x0"] : n["x1"]]):
            lx, ly, lw, lh = stats[r, :4]
            if (
                r
                and lx >= n["x0"] - 2
                and ly >= n["y0"] - 2
                and lx + lw <= n["x1"] + 2
                and ly + lh <= n["y1"] + 2
            ):
                holes.add(int(r))
    for r in range(1, len(stats)):
        if (
            r in region_value_ids
            or r in holes
            or not (150 < stats[r, 4] < 0.5 * labels.size)
        ):
            continue
        x, y, w, h = stats[r, :4]
        sub = (labels[y : y + h, x : x + w] == r).astype(np.uint8)
        dt = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
        py, px = np.unravel_index(dt.argmax(), dt.shape)
        cx, cy = x + px, y + py
        d = dt.max()  # digit height grows with the region's inscribed radius
        lo, hi = [(17, 30), (17, 36), (19, 43), (24, 58), (30, 66), (40, 70)][
            int(np.searchsorted([8, 12, 16, 22, 30], d, side="right"))
        ]
        heights = list(range(lo, hi + 1, 2))
        windows = [
            (cx - 45, cy - 45, cx + 45, cy + 45),
            (x - 6, y - 6, x + w + 6, y + h + 6),
        ]
        for window in windows:
            if window is windows[1] and (w > 330 or h > 330):
                continue
            hit = search.best(window, "0123456789", heights, accept=0.75)
            if not hit or region_of_box(hit) != r:
                continue
            if hit["digit"] == "1" and hit["score"] < 0.88:
                continue
            value, x0, x1 = None, hit["x"], hit["x"] + hit["w"]
            y0, y1 = hit["y"], hit["y"] + hit["h"]
            if hit["digit"] == "1":
                right = search.best(
                    (x1 - 4, y0 - 5, x1 + int(1.15 * hit["h"]) + 4, y1 + 5),
                    "0123456789",
                    [hit["h"] - 1, hit["h"], hit["h"] + 1],
                    accept=0.68,
                )
                if (
                    right
                    and abs(right["y"] - y0) <= 5
                    and right["x"] - x1 < 0.7 * hit["h"]
                    and region_of_box(right) in (r, 0)
                ):
                    value, x1 = int("1" + right["digit"]), right["x"] + right["w"]
                else:
                    value = 1
            else:
                left = search.best(
                    (x0 - int(1.15 * hit["h"]) - 4, y0 - 5, x0 + 4, y1 + 5),
                    "1",
                    [hit["h"] - 1, hit["h"], hit["h"] + 1],
                    accept=0.68,
                )
                if (
                    left
                    and abs(left["y"] - y0) <= 5
                    and x0 - (left["x"] + left["w"]) < 0.7 * hit["h"]
                ):
                    value, x0 = int("1" + hit["digit"]), left["x"]
                elif hit["digit"] != "0":
                    value = int(hit["digit"])
            if value and 1 <= value <= MAX_NUMBER:
                added.append(
                    dict(
                        value=value,
                        x0=int(x0),
                        y0=int(y0),
                        x1=int(x1),
                        y1=int(y1),
                        region=r,
                        rescued=True,
                    )
                )
                break
    return numbers + added


def pair_into_numbers(glyphs):
    for g in glyphs:
        g["h"], g["w"] = g["mask"].shape
    order = sorted(range(len(glyphs)), key=lambda i: glyphs[i]["x"])
    used, numbers = set(), []
    for i in order:
        if i in used:
            continue
        used.add(i)
        members = [i]
        gi = glyphs[i]
        best = None
        for j in order:
            if j in used:
                continue
            gj = glyphs[j]
            gap = gj["x"] - (gi["x"] + gi["w"])
            if (
                -2 <= gap < 0.6 * gi["h"]
                and abs(gi["h"] - gj["h"]) <= 0.15 * gi["h"]
                and abs(gi["y"] - gj["y"]) <= 0.2 * gi["h"]
            ):
                if best is None or gap < best[0]:
                    best = (gap, j)
        if best and 1 <= int(gi["digit"] + glyphs[best[1]]["digit"]) <= MAX_NUMBER:
            used.add(best[1])
            members.append(best[1])
        text = "".join(glyphs[k]["digit"] for k in members)
        if not 1 <= int(text) <= MAX_NUMBER:
            continue
        numbers.append(
            dict(
                value=int(text),
                members=members,
                x0=min(glyphs[k]["x"] for k in members),
                y0=min(glyphs[k]["y"] for k in members),
                x1=max(glyphs[k]["x"] + glyphs[k]["w"] for k in members),
                y1=max(glyphs[k]["y"] + glyphs[k]["h"] for k in members),
            )
        )
    return numbers


def attach_regions(numbers, glyphs, labels, stats, shape):
    height, width = shape
    for num in numbers:
        canvas = np.zeros(shape, np.uint8)
        for k in num["members"]:
            g = glyphs[k]
            canvas[g["y"] : g["y"] + g["h"], g["x"] : g["x"] + g["w"]] |= g[
                "mask"
            ].astype(np.uint8)
        pts = cv2.findNonZero(canvas)
        hull = cv2.convexHull(pts)
        filled = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(filled, hull, 1)
        filled = cv2.dilate(filled, np.ones((3, 3), np.uint8))
        seen = labels[(filled > 0) & (canvas == 0)]
        votes = collections.Counter()
        for lab_id, count in collections.Counter(seen.tolist()).items():
            if lab_id == 0:
                continue
            lx, ly, lw, lh = stats[lab_id, :4]
            inside_digit = (
                lx >= num["x0"] - 2
                and ly >= num["y0"] - 2
                and lx + lw <= num["x1"] + 2
                and ly + lh <= num["y1"] + 2
            )
            if not inside_digit:
                votes[lab_id] = count  # skip the little white holes inside 0/6/8/9
        num["region"] = int(votes.most_common(1)[0][0]) if votes else 0
    return numbers


def build_value_map(labels, stats, numbers, shape):
    """uint8 image: pixel value = number of the region it belongs to (0 = border line / unknown)."""
    region_value = {}
    for n in numbers:
        if n["region"]:
            region_value.setdefault(n["region"], n["value"])
    lookup = np.zeros(len(stats), np.uint8)
    for r, v in region_value.items():
        lookup[r] = v
    value_map = lookup[labels]
    # spread region colour onto the 1-2px of border line next to it, and into the digit pixels
    for _ in range(2):
        grown = cv2.dilate(value_map, np.ones((3, 3), np.uint8))
        value_map = np.where(value_map == 0, grown, value_map)
    return value_map, region_value


def main(path):
    path = Path(path)
    black, gray = load_black_mask(path)
    height, width = black.shape
    n_b, lab_b, st_b, _ = cv2.connectedComponentsWithStats(black, connectivity=8)
    main_id = 1 + int(np.argmax(st_b[1:, 4]))
    count, labels, stats = find_regions(black)
    lines = border_line_pixels(black, labels, stats)
    glyphs = classify_candidates(digit_candidates(black, lab_b, st_b, main_id, lines))
    numbers = pair_into_numbers(glyphs)
    numbers = attach_regions(numbers, glyphs, labels, stats, black.shape)

    free_img = black.copy()
    free_img[lines] = 0
    exemplars = [
        (g["digit"], g["mask"])
        for g in glyphs
        if g["source"] == "isolated" and g["score"] < 0.15 and g["h"] >= 17
    ]
    search = DigitSearch(free_img, exemplars)

    def region_of_box(hit):
        patch = labels[hit["y"] : hit["y"] + hit["h"], hit["x"] : hit["x"] + hit["w"]]
        ids = [i for i in np.unique(patch) if i and stats[i, 4] >= 100]
        votes = collections.Counter(patch[np.isin(patch, ids)].tolist())
        return int(votes.most_common(1)[0][0]) if votes else 0

    numbers = rescue_numbers(
        numbers, glyphs, search, labels, stats, black.shape, region_of_box
    )
    numbers = search_empty_regions(
        numbers,
        search,
        labels,
        stats,
        {n["region"] for n in numbers if n["region"]},
        region_of_box,
    )

    value_map, region_value = build_value_map(labels, stats, numbers, black.shape)
    hole_ids = set()
    for n in numbers:  # white bits inside a digit belong to its number
        for r in np.unique(labels[n["y0"] : n["y1"], n["x0"] : n["x1"]]):
            lx, ly, lw, lh = stats[r, :4]
            if (
                r
                and r != n["region"]
                and lx >= n["x0"] - 2
                and ly >= n["y0"] - 2
                and lx + lw <= n["x1"] + 2
                and ly + lh <= n["y1"] + 2
            ):
                hole_ids.add(int(r))
                value_map[labels == r] = n["value"]
    big_regions = [
        r
        for r in range(1, count)
        if stats[r, 4] > 150 and stats[r, 4] < 0.5 * height * width
    ]
    unlabeled = [r for r in big_regions if r not in region_value and r not in hole_ids]
    per_region = collections.defaultdict(set)
    for n in numbers:
        per_region[n["region"]].add(n["value"])
    conflicts = {r: sorted(v) for r, v in per_region.items() if len(v) > 1}
    print(
        f"{len(numbers)} numbers found | regions with a number: {len(region_value)} | "
        f"unlabeled regions >150px: {len(unlabeled)} | regions with conflicting numbers: {len(conflicts)}"
    )
    print(
        "count per number:",
        sorted(collections.Counter(n["value"] for n in numbers).items()),
    )

    ids = np.where(
        np.isin(np.arange(count), list(region_value))[labels], labels, 0
    ).astype(np.int32)
    for n in numbers:  # digit holes -> the number's region
        pass
    for r in hole_ids:
        owner = next(
            n["region"]
            for n in numbers
            if n["region"]
            and n["x0"] - 2 <= stats[r, 0]
            and stats[r, 0] + stats[r, 2] <= n["x1"] + 2
            and n["y0"] - 2 <= stats[r, 1]
            and stats[r, 1] + stats[r, 3] <= n["y1"] + 2
        )
        ids[labels == r] = owner
    for _ in range(2):  # spread ids over the 1-2px border/digit pixels
        grown = cv2.dilate(ids.astype(np.float32), np.ones((3, 3), np.uint8)).astype(
            np.int32
        )
        ids = np.where(ids == 0, grown, ids)
    id_img = np.dstack([(ids >> 8) & 255, ids & 255, np.zeros_like(ids)]).astype(
        np.uint8
    )
    Image.fromarray(id_img).save(path.with_name(path.stem + "_regionids.png"))
    out_png = path.with_name(path.stem + "_regions.png")
    Image.fromarray(value_map).save(out_png)
    data = dict(
        width=int(width),
        height=int(height),
        numbers=[
            dict(
                value=n["value"],
                x0=n["x0"],
                y0=n["y0"],
                x1=n["x1"],
                y1=n["y1"],
                region=n["region"],
            )
            for n in numbers
        ],
        region_values={str(r): int(v) for r, v in region_value.items()},
        unlabeled_regions=[
            dict(
                x=int(stats[r, 0]),
                y=int(stats[r, 1]),
                w=int(stats[r, 2]),
                h=int(stats[r, 3]),
            )
            for r in unlabeled
        ],
    )
    path.with_name(path.stem + "_data.json").write_text(json.dumps(data))
    return data, labels, stats, numbers, unlabeled, conflicts


if __name__ == "__main__":
    main(sys.argv[1])
