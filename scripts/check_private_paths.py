from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_PATHS = (
    "README.md",
    "CHANGELOG.md",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "docs",
    "examples",
    "reports",
    "notebooks",
    "prompts",
    ".github",
)
PERSONAL_PATH_PATTERNS = (
    re.compile(r"/Users/[^/\s]+/"),
    re.compile(r"/home/[^/\s]+/"),
    re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+\\"),
)


def main() -> int:
    findings = []
    for relative_path in PUBLIC_PATHS:
        target = ROOT / relative_path
        paths = [target] if target.is_file() else sorted(target.rglob("*")) if target.exists() else []
        for path in paths:
            if not path.is_file():
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (UnicodeError, OSError):
                continue
            for line_number, line in enumerate(lines, start=1):
                if any(pattern.search(line) for pattern in PERSONAL_PATH_PATTERNS):
                    findings.append(f"{path.relative_to(ROOT)}:{line_number}")

    if findings:
        print("Personal absolute paths found in public-facing files:", file=sys.stderr)
        print("\n".join(findings), file=sys.stderr)
        return 1
    print("No personal absolute paths found in public-facing files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
