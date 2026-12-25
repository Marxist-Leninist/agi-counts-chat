import hashlib,json,itertools
from field_verify import field_verify
p=json.load(open('field-panel.json'));checks=0
for c in p['cases']:
 for perm in itertools.permutations(c['records']):
  v=field_verify(c['kind'],c['key'],c['field'],list(perm));expected=c['expected']
  assert (v['value']==None and v['sources']==[]) if expected==None else [v['value'],v['sources']]==expected,(c['id'],v)
  checks+=1
bad=[[['M4','shelf',0,'A1','S1']],[['M4','shelf',True,'A1','S1']],[['M4','shelf',1,'A1','S1'],['M4','shelf',2,'A2','S1']],[['M4','shelf',1,17,'S1']],[['M4','shelf',2,'A2','S1'],['M4','owner',3,'A3']],[['M4','shelf',2**31,'A2','S1']]]
for rs in bad:assert field_verify('sample','M4','shelf',rs)['value'] is None
print('typed field verifier:',len(p['cases']),'cases',checks,'all-permutation checks',len(bad),'malformed negative controls')
