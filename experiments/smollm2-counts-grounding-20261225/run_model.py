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
panel=json.loads(P.joinpath('panel.json').read_text())
routes={r['id']:r for r in json.loads(P.joinpath('counts_routes.json').read_text())['results']}
base_sys='Answer the user accurately and concisely. Ask for clarification if the question is ambiguous. If you do not know, say so.'
def ground_sys(records):
 return base_sys+' Use only the source records below for questions about the synthetic lab register. State the answer and source ID if supported; otherwise say it is not in the supplied record.\n'+'\n'.join('[%s] %s'%(r['id'],r['text']) for r in records)
out={'model':'HuggingFaceTB/SmolLM2-135M-Instruct','revision':'12fd25f77366fa6b3b4b768ec3050bf629380bac','sha256':hashfile('model_quantized.onnx'),'params':134515000,'runtime':ort.__version__,'max_new':48,'decode':'greedy, identical base/hybrid','load_s':load_s,'cases':[]}
for c in panel['cases']:
 q=c['prompt'];r=routes[c['id']]
 a=generate(q,base_sys)
 if r['route']=='base':b={**a,'same_as_base':True,'route':'base'}
 elif r['route']=='count-grounded':b={**generate(q,ground_sys(r['evidence'])),'route':'count-grounded','source_ids':[x['id'] for x in r['evidence']]}
 else:b={'answer':'I do not have a matching source record for that question.','generated_tokens':0,'seconds':0.0,'route':'explicit-abstention','model_generated':False}
 row={'id':c['id'],'category':c['category'],'prompt':q,'base':a,'hybrid':b,'retrieval':r}
 print(json.dumps(row),flush=True);out['cases'].append(row)
 out['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 P.joinpath('results.partial.json').write_text(json.dumps(out,indent=2))
P.joinpath('results.json').write_text(json.dumps(out,indent=2))
print('COMPLETE',len(out['cases']),out['peak_rss_kib'],flush=True)
