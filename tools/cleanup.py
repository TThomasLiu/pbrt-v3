"""
Clean up the input/ and output/ folders under tools/ (keeps .gitkeep).

Usage:
    uv run cleanup.py
"""

import shutil
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent


def clear_dir(path: Path) -> None:
    if not path.exists():
        return
    for entry in path.iterdir():
        if entry.name == ".gitkeep":
            continue
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        print(f"Removed {entry}")


def main() -> None:
    clear_dir(TOOLS_DIR / "input")
    clear_dir(TOOLS_DIR / "output")
    print("Cleanup done.")


if __name__ == "__main__":
    main()
