import re
def field_verify(kind,key,field,records):
 if kind!='sample' or not isinstance(key,str) or not re.fullmatch('[A-Z][0-9]+',key) or field not in ('shelf','owner'):return {'value':None,'sources':[],'reason':'unsupported request'}
 if not isinstance(records,list) or len(records)>128:return {'value':None,'sources':[],'reason':'unsupported source bounds'}
 seen=set();hits=[]
 for r in records:
  if not isinstance(r,list) or len(r)!=5:return {'value':None,'sources':[],'reason':'malformed record'}
  k,f,rev,val,sid=r
  if not isinstance(k,str) or not re.fullmatch('[A-Z][0-9]+',k) or f not in ('shelf','owner') or type(rev)!=int or not 1<=rev<=2**31-1 or not isinstance(sid,str) or not re.fullmatch('S[0-9]+',sid) or sid in seen or (val is not None and (not isinstance(val,str) or not val or len(val)>80)):return {'value':None,'sources':[],'reason':'malformed record'}
  seen.add(sid)
  if k==key and f==field:hits.append(r)
 if not hits:return {'value':None,'sources':[],'reason':'no exact key/field'}
 latest=max(r[2] for r in hits);top=[r for r in hits if r[2]==latest];values={r[3] for r in top}
 if len(values)!=1 or None in values:return {'value':None,'sources':[],'reason':'conflict or tombstone at current revision'}
 return {'value':top[0][3],'sources':sorted(r[4] for r in top),'revision':latest,'reason':'exact typed current slot'}
