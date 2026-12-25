import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
import json,time,re,hashlib,resource
from pathlib import Path
import numpy as np,onnxruntime as ort
from tokenizers import Tokenizer
os.nice(19)
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
P=Path('.')
def hashfile(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024**2),b''): h.update(b)
 return h.hexdigest()
assert hashfile('model_quantized.onnx')=='ecc1a19eece6494e2963cf74f78ace35916e8d0b803168ddd41db00979f18e39'
assert hashfile('panel.json')=='66a74fe1b68808b9e1e46ba10d53ad3ed93974c217d5b3cd16850ff8160c1da1'
cfg=json.loads(P.joinpath('config.json').read_text())
tcfg=json.loads(P.joinpath('tokenizer_config.json').read_text())
print('template',tcfg.get('chat_template'),flush=True)
tok=Tokenizer.from_file('tokenizer.json')
opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1;opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL;opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
opt.enable_mem_pattern=False
t0=time.monotonic();session=ort.InferenceSession('model_quantized.onnx',sess_options=opt,providers=['CPUExecutionProvider'])
load_s=time.monotonic()-t0
inputs=session.get_inputs();outs=session.get_outputs()
print('load seconds',load_s,'inputs',[(x.name,x.shape,x.type) for x in inputs[:5]],'outputs',[(x.name,x.shape,x.type) for x in outs[:5]],flush=True)
assert any(x.name=='logits' for x in outs)
input_names={x.name:x for x in inputs};out_names=[x.name for x in outs]
kv=[x for x in inputs if x.name.startswith('past_key_values.')]
assert len(kv)==2*cfg['num_hidden_layers']
dtype={'tensor(float)':np.float32,'tensor(float16)':np.float16}
def arr64(x):return np.asarray(x,dtype=np.int64)
def prompt_text(user,system):
 return '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+user+'<|im_end|>\n<|im_start|>assistant\n'
assert '<|im_start|>' in tcfg['chat_template'] and '<|im_end|>' in tcfg['chat_template']
eos={int(cfg['eos_token_id'])} if isinstance(cfg['eos_token_id'],int) else set(cfg['eos_token_id'])
for tag in ['<|im_end|>','<|endoftext|>']:
 i=tok.token_to_id(tag)
 if i is not None:eos.add(i)
def generate(q,system,max_new=48):
 text=prompt_text(q,system)
 prompt=tok.encode(text,add_special_tokens=False).ids
 assert len(prompt)<400
 feeds={}
 for x in kv:
  shape=[1,cfg.get('num_key_value_heads',cfg['num_attention_heads']),0,cfg['hidden_size']//cfg['num_attention_heads']]
  feeds[x.name]=np.empty(shape,dtype=dtype[x.type])
 result=[];start=time.monotonic()
 cur=prompt;seen=0;reason='length'
 for step in range(max_new):
  feeds['input_ids']=arr64([cur])
  if 'attention_mask' in input_names:feeds['attention_mask']=np.ones((1,seen+len(cur)),dtype=np.int64)
  if 'position_ids' in input_names:feeds['position_ids']=arr64([list(range(seen,seen+len(cur)))])
  if 'use_cache_branch' in input_names:feeds['use_cache_branch']=np.asarray([seen>0],dtype=np.bool_)
  assert set(feeds)==set(input_names),(set(input_names)-set(feeds))
  outputs=dict(zip(out_names,session.run(None,feeds)))
  logits=outputs['logits'][0,-1,:]
  assert np.isfinite(logits).all()
  k=int(np.argmax(logits))
  if k in eos:reason='eos';break
  result.append(k);seen+=len(cur);cur=[k]
  for x in kv:
   n='present.'+x.name.split('.',1)[1]
   assert n in outputs,n
   feeds[x.name]=outputs[n]
 dt=time.monotonic()-start
 return {'answer':tok.decode(result,skip_special_tokens=True).strip(),'generated_tokens':len(result),'prompt_tokens':len(prompt),'seconds':dt,'stop':reason}

from field_verify import field_verify
p=json.loads(P.joinpath('field-panel.json').read_text())
rows=[]
sys='Answer accurately and concisely. Ask for clarification if ambiguous. If you do not know, say so.'
for c in p['cases']:
 q=f"What is the current {c['field']} for sample {c['key']} in the lab register?"
 records='\n'.join(f"[{r[4]}] Sample {r[0]}, field {r[1]}, revision {r[2]}, value {r[3] if r[3] is not None else 'withdrawn'}" for r in c['records'])
 base=generate(q,sys,max_new=32)
 naive=generate(q,sys+' Use the latest revision for the exact sample and field. If missing, withdrawn or conflicting, say unknown. Source records:\n'+records,max_new=32)
 typed=field_verify(c['kind'],c['key'],c['field'],c['records'])
 row={'id':c['id'],'question':q,'base':base,'naive_conditioned':naive,'typed':typed}
 print(json.dumps(row),flush=True);rows.append(row)
 P.joinpath('field-results.partial.json').write_text(json.dumps(rows,indent=2))
P.joinpath('field-results.json').write_text(json.dumps({'cases':rows,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'scope':'same actual frozen ONNX greedy model; all-record naive conditioning vs deterministic typed authoritative field resolver (not neural output)'},indent=2))
