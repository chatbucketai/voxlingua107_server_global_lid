"""Check tracked startup files without installing dependencies or running app code."""
import json
import re
import subprocess
from pathlib import Path

STARTUP = re.compile(r"(?:^|[\s;&|])node(?:\.exe)?\s+['\"]?(?:[./\\]+)?(?:frontend[/\\])?init(?:\.[cm]?js)?['\"]?(?=$|[\s;&|])", re.I)
HIDDEN = re.compile(r"(?<=\S)[ \t]{100,}\S.{300,}")
SOURCE_SUFFIXES = {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"}
UNEXPECTED_STARTUP = {"init", "frontend/init", "chat/init"}

def find_issues():
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    for name in filter(None, tracked):
        path = Path(name)
        if name in UNEXPECTED_STARTUP:
            yield f"{name}: unexpected startup file"
        if path.is_symlink() or not path.is_file():
            continue
        if path.name == "package.json":
            manifest = json.loads(path.read_text(encoding="utf-8-sig"))
            for script, command in manifest.get("scripts", {}).items():
                if isinstance(command, str) and STARTUP.search(command):
                    yield f"{name}: unexpected startup command in {script}"
        if path.suffix in SOURCE_SUFFIXES and not name.endswith((".min.js", ".bundle.js")):
            with path.open(encoding="utf-8", errors="replace") as source:
                for number, line in enumerate(source, 1):
                    if HIDDEN.search(line):
                        yield f"{name}:{number}: code hidden after excessive whitespace"

if __name__ == "__main__":
    issues = list(find_issues())
    if issues:
        raise SystemExit("\n".join(issues))
    print("Startup source checks passed")
