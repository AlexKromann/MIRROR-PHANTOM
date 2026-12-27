from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/Phase-6A'
P=ROOT/'experiments/p6-a-qualification-protocol.json'
def verify():
    h=hashlib.sha256(P.read_bytes()).hexdigest()
    assert h==P.with_suffix('.sha256').read_text().strip()
    return h
def write(name,data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
