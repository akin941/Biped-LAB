"""Regenerate the committed biped models from ``BipedParams`` (WP4-02, G4.5).

Writes ``simulation/custom-biped/<name>.xml`` for every entry of
``bipedlab.design.biped.VARIANTS`` (biped_v1, the DS3218MG build biped_ds3218 and its
buildable layout biped_ds3218b), and the 1.2 m simulation robot biped_v3 (WP8-01), with and
without arms (WP8-04).

Usage: uv run python scripts/gen_biped.py [--check]
``--check`` exits 1 if the committed file differs from the generator's output.
"""

from __future__ import annotations

import argparse

from bipedlab import REPO_ROOT
from bipedlab.design import biped, biped_v3

OUT_DIR = REPO_ROOT / "simulation/custom-biped"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args()
    texts = {name: biped.to_mjcf(params) for name, params in biped.VARIANTS.items()}
    texts |= {p.name: biped_v3.to_mjcf(p) for p in (biped_v3.V3, biped_v3.V3_ARMS)}
    for name, text in texts.items():
        out = OUT_DIR / f"{name}.xml"
        if args.check:
            if not out.is_file() or out.read_text() != text:
                raise SystemExit(f"{out} is stale; run scripts/gen_biped.py")
            print(f"{out} is up to date")
            continue
        out.write_text(text)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
