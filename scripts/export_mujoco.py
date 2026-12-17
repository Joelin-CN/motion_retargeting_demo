"""Regenerate the checked-in MJCF files from the robot configurations."""

from pathlib import Path

from armcontrol.model import SerialArm
from armcontrol.mujoco_backend import build_mjcf

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    for config_path in sorted((ROOT / "configs" / "robots").glob("*.json")):
        arm = SerialArm.from_json(config_path)
        output = ROOT / "assets" / "robots" / f"{arm.name}.xml"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(build_mjcf(arm), encoding="utf-8", newline="\n")
        print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
