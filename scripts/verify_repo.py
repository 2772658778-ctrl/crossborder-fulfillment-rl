#!/usr/bin/env python3
"""Unified verification script for crossborder_fulfillment_rl.

Runs compile check, pytest (if tests exist), and optional smoke commands.
Exit 0 = all checks passed; non-zero = something failed.

Usage:
    python scripts/verify_repo.py              # run all checks
    python scripts/verify_repo.py --skip-smoke # skip smoke commands
"""

import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
TESTS_DIR = REPO_ROOT / "tests"


def run(cmd: list[str], label: str, cwd: Path = REPO_ROOT) -> bool:
    """Run a command, print output, return True on success."""
    print(f"\n--- {label} ---")
    print(f"  $ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)
    if result.returncode != 0:
        print(f"  FAIL (exit {result.returncode})")
        return False
    print(f"  OK")
    return True


def check_compile() -> bool:
    """Compile all Python files under src/ and scripts/."""
    targets = []
    if SRC_DIR.exists():
        targets.append(str(SRC_DIR))
    if SCRIPTS_DIR.exists():
        targets.append(str(SCRIPTS_DIR))
    if not targets:
        print("\n--- Compile check ---")
        print("  SKIP (no src/ or scripts/ directory yet)")
        return True
    return run(
        [sys.executable, "-m", "compileall", "-q", *targets],
        "Compile check (python -m compileall src scripts)",
    )


def check_pytest() -> bool:
    """Run pytest if tests/ directory exists with test files."""
    if not TESTS_DIR.exists():
        print("\n--- Pytest ---")
        print("  SKIP (no tests/ directory)")
        return True
    test_files = list(TESTS_DIR.glob("test_*.py"))
    if not test_files:
        print("\n--- Pytest ---")
        print("  SKIP (no test_*.py files found)")
        return True
    return run(
        [sys.executable, "-m", "pytest", str(TESTS_DIR), "-v", "--tb=short"],
        "Pytest",
    )


def check_smoke() -> bool:
    """Placeholder for smoke tests. Extend as project grows."""
    # TODO: Add smoke commands here as the project matures.
    # Examples:
    #   - python scripts/01_build_world.py --dry-run
    #   - python -c "from crossborder_fulfillment_rl.config import load_yaml"
    print("\n--- Smoke tests ---")
    print("  SKIP (no smoke commands configured yet)")
    return True


def main() -> int:
    skip_smoke = "--skip-smoke" in sys.argv

    results = {
        "compile": check_compile(),
        "pytest": check_pytest(),
        "smoke": True if skip_smoke else check_smoke(),
    }

    print("\n=== Verification Summary ===")
    all_ok = True
    for name, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status}")
        if not ok:
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
