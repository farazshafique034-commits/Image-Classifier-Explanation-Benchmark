"""Read one saved equal-area A/B comparison."""

import json


SHARED_FIELDS = (
    "image_sha256", "case_target", "target_index", "fill", "radius_in_patches",
    "patch_size_px", "patches_per_region", "patches_in_overlap",
    "a_row", "a_column", "b_row", "b_column",
)


def load_evidence(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    rows = summary.get("rows")
    if summary.get("schema_version") != 2 or not isinstance(rows, list) or not rows:
        raise ValueError("This folder does not contain a v2 A/B comparison.")

    first = rows[0]
    context = {field: first[field] for field in SHARED_FIELDS}
    if any(row[field] != expected for row in rows[1:] for field, expected in context.items()):
        raise ValueError("The saved classifier rows describe different A/B comparisons.")

    patch_count = context["patches_per_region"]
    patch_size = context["patch_size_px"]
    if patch_count < 1 or patch_size < 1:
        raise ValueError("The saved patch geometry is invalid.")
    side = summary.get("scoring_grid_side")
    if side is not None and (not isinstance(side, int) or side < 1 or patch_count > side ** 2):
        raise ValueError("The saved scoring grid is invalid.")

    return {
        "directory": directory,
        "summary": summary,
        "rows": rows,
        "context": context,
        "pixel_area": patch_count * patch_size ** 2,
        "coverage": patch_count / side ** 2 if side is not None else None,
    }
