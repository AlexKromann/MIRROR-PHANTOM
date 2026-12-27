"""Build a static server-ready and offline preview from the release candidate's inert simulation fixture."""
if not __debug__:
    raise RuntimeError('Release validation requires Python assertions to be enabled')
from pathlib import Path
import hashlib,json,shutil,re
ROOT=Path(__file__).resolve().parents[1];SITE=ROOT/'site';WEB=ROOT/'web'
def no_duplicates(pairs):
 out={}
 for k,v in pairs:
  if k in out:raise ValueError("Duplicate key "+k)
  out[k]=v
 return out
def reject_constant(x):raise ValueError("Nonfinite JSON "+x)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'),object_pairs_hook=no_duplicates,parse_constant=reject_constant)
def serial(x):return json.dumps(x,allow_nan=False,separators=(',',':'),ensure_ascii=True).replace('<','\\u003c')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 d=read(ROOT/'fixtures/replay-data.json')
 assert d['schema']=='mirror-phantom-6c-replay/1.0' and d['adaptation']=='HOLD'
 cases=d['cases'];assert len(cases)==20 and len({x['id'] for x in cases})==20
 static={"index.html","offline.html","research.html","_headers","robots.txt","asset-manifest.json","LICENSE","ASSET-TERMS.md"}
 static.update("assets/"+name for name in ("style.css","browser.js","physics.js","render3d.js","app.js","favicon.png"))
 static.update("data/"+c["id"]+".json" for c in cases)
 assert not SITE.is_symlink() and not SITE.is_junction(),"Linked site root"
 for entry in SITE.rglob("*"):
  rel=entry.relative_to(SITE).as_posix()
  assert not entry.is_symlink() and not entry.is_junction() and entry.resolve().is_relative_to(SITE),"Linked site entry"
  assert rel in ({"data","assets"} if entry.is_dir() else static),"Unexpected site entry: "+rel
 (SITE/'data').mkdir(parents=True,exist_ok=True);(SITE/'assets').mkdir(exist_ok=True)
 index=[]
 for c in cases:
  assert re.fullmatch(r'68(?:11|12)-[a-z_]+',c['id']) and c['shadow']['adaptation']=='HOLD'
  assert len(c['sequence'])==553 and len(c['t'])==553 and len(c['q'])==553
  p=SITE/'data'/(c['id']+'.json');p.write_text(serial(c),encoding='utf-8')
  assert p.stat().st_size<=1_200_000 and read(p)==c
  index.append(dict(id=c['id'],n=c['n'],source=c['source'],bytes=p.stat().st_size,sha256=sha(p)))
 initial=next(x for x in cases if x['id']=='6812-persistent')
 boot=dict(schema=d['schema'],adaptation=d['adaptation'],initial=initial,index=index,aggregate=d['aggregate'])
 tpl=(WEB/'template.html').read_text(encoding='utf-8-sig')
 for name in ['style.css','browser.js','physics.js','render3d.js','app.js','favicon.png']:
  shutil.copyfile(WEB/name,SITE/'assets'/name)
    # Each served case is a bounded, hash-checked data resource; offline embeds inert JSON.
 hosted=tpl.replace('__DATA__',serial(boot))
 offline=tpl.replace('__DATA__',serial(dict(**boot,offline={x['id']:x for x in cases})))
 (SITE/'index.html').write_text(hosted,encoding='utf-8')
 (SITE/'offline.html').write_text(offline,encoding='utf-8')
 shutil.copyfile(WEB/'research.html',SITE/'research.html')
 for name in ('LICENSE','ASSET-TERMS.md'):
  shutil.copyfile(ROOT/name,SITE/name)
 headers="""/*
  Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; object-src 'none'; form-action 'none'; frame-ancestors 'self'
  X-Content-Type-Options: nosniff
  Referrer-Policy: no-referrer
  Permissions-Policy: camera=(), microphone=(), geolocation=()
  X-Robots-Tag: noindex, nofollow
"""
 (SITE/'_headers').write_text(headers,encoding='utf-8')
 (SITE/'robots.txt').write_text('User-agent: *\nDisallow: /\n',encoding='utf-8')
 paths=[SITE/name for name in sorted(static-{"asset-manifest.json"})]
 assert all(p.is_file() for p in paths),"Missing generated asset"
 manifest=[dict(path=p.relative_to(SITE).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in paths]
 assert max(x['bytes'] for x in manifest)<25*1024*1024
 (SITE/'asset-manifest.json').write_text(json.dumps({'release':'HOLD','assets':manifest,'fixture_sha256':sha(ROOT/'fixtures/replay-data.json')},indent=2),encoding='utf-8')
 print('Static files',len(manifest)+1,'hosted HTML',len(hosted.encode()),'offline HTML',len(offline.encode()),'bytes')
if __name__=='__main__':main()


