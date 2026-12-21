from pathlib import Path
p=Path('trigger16.py')
s=p.read_text()
s=s[:s.index('policies=')]+'''from safe17 import rank
policies=['paired','remove','average','ego','bypass']
'''+s[s.index('def rollout'):]
s=s[:s.index('  # The original policy')]+'''  # Reject any new predicted ego contact vs the original generator, as well as vs the ego reference.
  f=(.7*F+.3*S).mean(0)
  selfevent=e[:,:,:ne]>=1.
  dominated=(selfevent&~selfevent[:,z:z+1,:]).any((0,2))
  eligible &= ~dominated & (f<=f[z])
  assert eligible[z]
  # Gate on actionable conflict. Ignore background pairs which are unaffected by every eligible proposal.
  active=np.ptp(e[:,eligible,ne:],axis=1)>1e-10
  alarm=int(f[z]>.05 or np.any((e[:,z,ne:]>0)&active))
  result={}
  if not alarm or eligible.sum()==1:
   self.ledger.append({key:[original,original,original,0.,0.,alarm] for key in policies})
   return original
  for key,mode in [('paired','res'),('remove','resplain'),('average','plain')]:
   k,r,B,X=rank(f[None],eligible[None],mild[None],cost[None],np.array([z]),e[None],e[None,:,z:z+1,:],np.ones((1,2))*.5,mode,ne)
   a,b=int(r[0]),int(k[0])
   assert f[b]<=f[a]<=f[z]
   result[key]=[original,a,b,float(X[0,b]),float(f[z]-f[b]),alarm]
  result['bypass']=[original,a,original,0.,0.,alarm]
  result['ego']=[original,a,a,0.,float(f[z]-f[a]),alarm]
''' + s[s.index('  self.ledger.append(result)'):]
s=s.replace('  for t in range(91):','''  close=[];trace=[];decisions=[]
  for t in range(91):
   if os.getenv('TRACE17'):trace.append(np.array(reader.read(env.c_envs)))
''').replace('   if other:final[mask]', '''   if os.getenv('TRACE17'):decisions.append(commands[-1] if p._using_pdm else {})
   if other:final[mask]''').replace('   for _,i,l,g in pairs5.edges','''   for _,i,l,g in audit14.edges(env.c_envs):
    if g>=-2.5:close.append([t+1,int(min(i,l)),int(max(i,l)),float(max(0,-1-g))])
   for _,i,l,g in pairs5.edges''')
s=s.replace('  out.update(alarms=', '''  if os.getenv('TRACE17'):
    trace.append(np.array(reader.read(env.c_envs)))
    np.savez_compressed(Path(os.getenv('TRACE17'))/f'{j}_{bg}_{method}.npz',trace=np.stack(trace),off=off,ego=k,commands=json.dumps(decisions))
  out['close']=close
  out.update(alarms=''')
s='import os\n'+s
Path('rated17.py').write_text(s)

