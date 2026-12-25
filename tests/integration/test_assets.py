import hashlib
import json
from humanoid_wbc.simulation.model import ASSETS, REVISION


def test_pinned_vendor_files_unchanged():
    manifest = json.loads((ASSETS / "vendor_manifest.json").read_text())
    assert manifest["revision"] == REVISION
    for relative, expected in manifest["sha256"].items():
        assert hashlib.sha256((ASSETS / "vendor" / relative).read_bytes()).hexdigest() == expected, relative
