from pathlib import Path
import json,hashlib
PROTOCOL=Path("experiments/p5-6-protocol.json")
P=json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
OUT=Path("results/Phase-5F")
def verify():
    h=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    assert h==PROTOCOL.with_suffix(".sha256").read_text().strip()
    return h
