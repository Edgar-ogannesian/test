from __future__ import annotations
import sys
import subprocess
from pathlib import Path
import re
from typing import Match


def main() -> None:
    projectRoot: Path = Path(__file__).parent.parent
    testsDir: Path = projectRoot / "testML" / "tests"
    
    cmd: list[str] = [
        sys.executable,
        "-m",
        "pytest",
        str(testsDir),
    ]
    
    result: subprocess.CompletedProcess[str] = subprocess.run(
        cmd, capture_output=True, text=True
    )
    
    output: str = result.stdout + result.stderr
    
    passedMatch: Match[str] | None = re.search(r'(\d+) passed', output)
    failedMatch: Match[str] | None = re.search(r'(\d+) failed', output)
    
    passed: int = int(passedMatch.group(1)) if passedMatch else 0
    failed: int = int(failedMatch.group(1)) if failedMatch else 0
    total: int = passed + failed
    
    if total > 0:
        print(f"Всего тестов {total}")
        print(f"Пройдено {passed}")
        print(f"Провалено {failed}")
    
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()

