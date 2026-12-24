"""Fetch the NAB data and labels into data/NAB (sparse git clone)."""
import subprocess
from pathlib import Path

URL = "https://github.com/numenta/NAB.git"
target = Path("data/NAB")

if (target / "labels").exists():
    print("already there:", target)
else:
    target.parent.mkdir(exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none",
                    "--sparse", URL, str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "sparse-checkout", "set",
                    "data", "labels"], check=True)
