"""Offline private synthetic example CLI. No network, hardware or experiment archives required."""
import argparse,json
from pathlib import Path
from .schema import document,make_scenario,digest,MAX_ROWS
from .synthetic import run,packets
from dataclasses import asdict

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--protocol-sha256",required=True)
    p.add_argument("--frames",type=int,default=320);p.add_argument("--joints",type=int,default=2);a=p.parse_args()
    if not 1<=a.frames<=MAX_ROWS:raise ValueError("frame count")
    stream,rows=run(a.frames,a.joints)
    source=digest([asdict(x) for i in range(a.frames) for x in packets(i,a.joints)])
    proposal=stream.shadow();s=make_scenario("synthetic-demo","synthetic_measurement",stream,rows,source,shadow=proposal)
    rendered=json.dumps(document(a.protocol_sha256,[s]),indent=2,allow_nan=False)+"\n"
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(rendered,encoding="utf-8")
    print("Research demo:",a.frames,"frames; HOLD")
if __name__=="__main__":main()
