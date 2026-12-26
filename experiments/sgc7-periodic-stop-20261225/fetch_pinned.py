from pathlib import Path
import urllib.request,hashlib
base='https://opentransformers.dynv6.net/scagi-counts-chat/'
pairs=[('sgc7_app.js?v=7','sgc7_app.original.js',29368,'d0a816cd3065f0034cfab63cc57b5685fa6c18a283c8787baeb7c37487697e5d'),('sgc7_alpha_canon.js?v=7','sgc7_alpha_canon.js',12834,'ce52f4125a1f1543bc2b59ac8ca7a196ab4f17c5a9e58244f87d3963cd99174a'),('neural_engine.js?v=6','neural_engine.js',34249,'c0b97101e37edbff96a19d1f693cf2dff596089a2256d057b57335ebcb1ead36'),('sgc6_engine.js?v=6.1','sgc6_engine.js',37231,'a779daabe83bba0867643fb1378cba11d71244a26b1a7e0a72911b87fd3f3340'),('assets/tok_r50k_4096.bin','tok_r50k_4096.bin',46349,'22b703cfb72b395681d78101b7d16e66b1f01a441971fa3311914edd63fc24e1'),('assets/scagi_sgc7_generalize_10m_q4.sgm6?v=7','scagi_sgc7_generalize_10m_q4.sgm6',5582504,'955b74e814112962ac69c2fc4bf4d2766bdb10dddd28db6e89db165a8bc84ffe')]
for url,n,size,h in pairs:
 p=Path(n)
 if p.exists():
  assert p.stat().st_size==size and hashlib.sha256(p.read_bytes()).hexdigest()==h;continue
 with urllib.request.urlopen(base+url,timeout=30) as r:b=r.read(size+1)
 assert len(b)==size and hashlib.sha256(b).hexdigest()==h,(n,len(b),hashlib.sha256(b).hexdigest())
 p.write_bytes(b)
 print(n,size,h)
