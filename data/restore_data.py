"""Restore large NPZ inputs from the split assets of the v1.0.4-submission release."""

import argparse
from pathlib import Path


FILES = {
    "q_pretraining.npz": "q_pretraining.npz.part",
    "phonon_targets13.npz": "phonon_targets13.npz.part",
    "marmousi13.npz": "marmousi13.npz.part",
}


def restore(parts_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, prefix in FILES.items():
        parts = sorted(parts_dir.glob(prefix + "*"))
        if not parts:
            raise FileNotFoundError(f"No release parts found for {filename} in {parts_dir}")
        target = output_dir / filename
        with target.open("wb") as dst:
            for part in parts:
                with part.open("rb") as src:
                    while True:
                        block = src.read(1024 * 1024)
                        if not block:
                            break
                        dst.write(block)
        print(f"restored {target} from {len(parts)} parts")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    restore(args.parts_dir, args.output_dir)


if __name__ == "__main__":
    main()

