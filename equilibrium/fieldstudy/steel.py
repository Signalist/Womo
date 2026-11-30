"""Real TCP deployments of the original elastic design loop on native EBSD maps."""
import argparse
import hashlib
import json
import socket
import struct
import subprocess
import sys
from time import perf_counter,process_time
import numpy as np
from fetch import CACHE,HERE
from server import recv,send,HEADER,packed,unpacked
sys.path.insert(0,str(HERE.parent/'preflight'))
from select_record import Choice,decode,select
from service import ServiceJudge,source_packet
from energy import coercivity
from loop import connection
from majorize import MajorPolicy
from propose import problem
from validation import Validator

SET,DENSITY,BUY,HOST,DIAG,STOP=range(6)
CHECKS=(1,4,8,16,24,32)
METHODS=('full','region','hosted')


def libraries():
    t=np.loadtxt(CACHE/'steel.ang')
    labels=t[:,-1].astype(int).reshape(100,117)
    assert (labels==1).sum()==5657 and (labels==2).sum()==6043
    assert np.allclose(t[:,3].reshape(100,117)[0],1.5*np.arange(117))
    assert np.allclose(t[:,4].reshape(100,117)[:,0],1.5*np.arange(100))
    mod=np.take([0.,225.4,248.3],labels)/236.85
    origins=[(z,x) for z in range(0,85,16) for x in range(0,86,32)]
    order=np.random.default_rng(72881).permutation(len(origins))
    return [(origins[j],np.stack([mod[z+dz:z+dz+8,x+dx:x+dx+16].ravel()
              for dz in (0,8) for dx in (0,16)])) for j in order for z,x in [origins[j]]]


def mechanics(ny,maps):
    c,_,_=problem(ny,118,'iid',count=4)
    c.maps=maps
    c.Z=np.array([[1.],[0.],[0.],[0.]])
    c.force=c.sys.ports@c.Z
    return c


def lift(rho):return rho.reshape(4,8).repeat(2,0).repeat(2,1).ravel()


def candidates(m,loaded_only=False):
    small=m.reshape(4,4,2,8,2).mean(axis=(2,4)).reshape(4,-1)
    c=mechanics(4,small)
    p=MajorPolicy('galerkin',1)
    x=np.full(32,.43)
    for st in range(1,33):
        _,ids,_,nx,_=p.run(c,x)
        if st in CHECKS:
            rho=c.modulus(x)[0]
            if loaded_only:
                from scipy.ndimage import label
                cc,_=label(rho.reshape(4,8)>=.25)
                seen=np.unique(cc[:,0])
                patch=np.abs((np.arange(4)+.5)/4-.8)<=.125
                connected=bool(np.any(np.isin(cc[patch,-1],seen[seen>0])))
            else:
                connected=connection(rho,4,1.)[0]
            valid=bool(connected and rho.mean()<=.430001)
            yield st,rho,int(ids[0]),valid,c.solves
        x=nx


class History:
    def __init__(self,choice,lam):
        self.choice,self.lam,self.memory=choice,lam,[]
        self.decode=ServiceJudge.bounds.__get__(self)

    def check(self,young,target,first,buy):
        low,high=np.zeros(4),np.full(4,np.inf)
        inv=1/young
        scale=np.sqrt(inv.max(1)/self.lam)
        def add(record,source):
            l,h=self.decode(record,source,young,inv,scale)
            np.maximum(low,l,out=low)
            np.minimum(high,h,out=high)
        for record,source in self.memory:add(record,source)
        pending=np.ones(4,bool)
        ids=[]
        while low.max()<=target<high.max() and pending.any():
            j=first if not ids else int(np.argmax(np.where(pending,high,-np.inf)))
            data=buy(j)
            add(data,young[j])
            self.memory.append((data,young[j].copy()))
            pending[j]=False
            ids.append(j)
        self.memory=self.memory[-6:]
        if low.max()<=target<high.max():raise ArithmeticError('unresolved FE case')
        return bool(high.max()<=target),dict(ids=ids,lo=low.tolist(),hi=high.tolist())


def serve():
    libs=libraries()
    lam=coercivity(mechanics(8,libs[0][1]))
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        s.listen(1)
        print(s.getsockname()[1],flush=True)
        sock,_=s.accept()
        with sock:
            sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            while True:
                op,body=recv(sock)
                t=process_time()
                if op==STOP:
                    send(sock,op,b'')
                    return
                if op==SET:
                    idx,mode=body[:2]
                    c=mechanics(8,libs[idx][1])
                    layout=decode(np.frombuffer(body[2:],dtype='u1'),8,0.) if body[2:] else None
                    choice=Choice('region',layout.count,layout) if layout else Choice('full',128)
                    hist=History(choice,lam)
                    rows=[]
                    cpu=0.
                    result=b''
                elif op in (DENSITY,HOST):
                    rho=unpacked(body[:32*8])
                    young=c.maps*(1e-9+(1-1e-9)*lift(rho)**3)
                    inv=1/young
                    def purchase(j):
                        return source_packet(c,young[j],young,inv,choice.kind,choice.layout)
                    if op==HOST:
                        first,threshold=struct.unpack('!Bd',body[256:])
                        yes,d=hist.check(young,threshold,first,purchase)
                        rows.append(d)
                        result=bytes([int(yes)])
                    else:
                        rows.append(dict(ids=[]))
                        result=b''
                elif op==BUY:
                    j=body[0]
                    rows[-1]['ids'].append(j)
                    result=purchase(j)
                elif op==DIAG:
                    result=json.dumps(dict(rows=rows,cpu=cpu,fine=c.solves)).encode()
                else:raise ValueError('unexpected opcode')
                cpu+=process_time()-t
                send(sock,op,result)


def deploy(s,idx,m,threshold,method,lam,loaded_only):
    calls=sent=received=0
    def rpc(cmd,body):
        nonlocal calls,sent,received
        send(s,cmd,body)
        op,data=recv(s)
        assert op==cmd
        calls+=1
        sent+=len(body)+HEADER.size
        received+=len(data)+HEADER.size
        return data
    start,cpu=perf_counter(),process_time()
    choice=select(m,8,scope='reuse',epsilon=0.) if method=='region' else Choice('full',128)
    hist=History(choice,lam)
    rpc(SET,bytes([idx,METHODS.index(method)])+(choice.layout.codes.tobytes() if choice.layout else b''))
    steps=[]
    for st,rho,first,valid,coarse in candidates(m,loaded_only):
        yes=False
        d=None
        if valid:
            if method=='hosted':
                yes=bool(rpc(HOST,packed(rho)+struct.pack('!Bd',first,threshold))[0])
            else:
                rpc(DENSITY,packed(rho))
                young=m*(1e-9+(1-1e-9)*lift(rho)**3)
                yes,d=hist.check(young,threshold,first,lambda j:rpc(BUY,bytes([j])))
        steps.append(dict(step=st,rho=hashlib.sha256(rho.tobytes()).hexdigest(),yes=yes,valid=valid,diag=d))
        if yes:break
    row=dict(seconds=perf_counter()-start,client_cpu=process_time()-cpu,sent=sent,received=received,
             calls=calls,coarse=coarse,values=choice.values)
    audit=json.loads(rpc(DIAG,b''))
    records=iter(audit['rows'])
    for p in steps:
        if not p['valid']:continue
        server=next(records)
        if p['diag'] is None:p['diag']=server
        assert p['diag']['ids']==server['ids']
    assert next(records,None) is None
    return dict(**row,steps=steps,fine=audit['fine'],worker_cpu=audit['cpu'])


def run(dev,out,loaded_only=False):
    libs=libraries()
    validator=Validator(8,1.)
    z=np.array([[1.],[0.],[0.],[0.]])
    uniform=float(validator.values(np.full(128,.43),np.ones((1,128)),z)[0])
    lam=coercivity(mechanics(8,libs[0][1]))
    start=perf_counter()
    worker=subprocess.Popen([sys.executable,__file__,'--worker'],stdout=subprocess.PIPE,text=True)
    s=socket.create_connection(('127.0.0.1',int(worker.stdout.readline())),timeout=30)
    s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    setup=perf_counter()-start
    rows=[]
    try:
        for i in (range(2) if dev else range(2,18)):
            origin,m=libs[i]
            threshold=(.7,.45)[i%2]*uniform
            truth={}
            for st,rho,first,valid,coarse in candidates(m,loaded_only):
                scores=validator.values(lift(rho),m,z)
                truth[st]=dict(scores=scores.tolist(),valid=valid,yes=bool(valid and scores.max()<=threshold),
                               rho=hashlib.sha256(rho.tobytes()).hexdigest())
            methods={}
            for method in np.random.default_rng(73001+i).permutation(METHODS):
                row=deploy(s,i,m,threshold,str(method),lam,loaded_only)
                for rec in row['steps']:
                    tr=truth[rec['step']]
                    assert rec['rho']==tr['rho'] and rec['yes']==tr['yes'] and rec['valid']==tr['valid']
                    if rec['valid']:
                        val=np.array(tr['scores'])
                        assert np.all(np.array(rec['diag']['lo'])<=val*(1+1e-9))
                        assert np.all(np.array(rec['diag']['hi'])>=val*(1-1e-9))
                methods[str(method)]=row
            visits=lambda r:[p['diag']['ids'] if p['valid'] else [] for p in r['steps']]
            assert all(visits(met)==visits(methods['full']) for met in methods.values())
            rows.append(dict(i=i,origin=origin,threshold=threshold,reference=truth,methods=methods,
                             reference_coarse=coarse))
        out.write_text(json.dumps(dict(uniform=uniform,lam=lam,startup=setup,rows=rows),allow_nan=False)+'\n')
        print('verified',len(rows),'elastic design catalogues')
    finally:
        send(s,STOP,b'')
        recv(s)
        s.close()
        if worker.wait(timeout=10):raise RuntimeError('elastic service exited abnormally')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worker',action='store_true')
    p.add_argument('--loaded-only',action='store_true')
    p.add_argument('--dev',action='store_true')
    p.add_argument('--output',type=__import__('pathlib').Path)
    a=p.parse_args()
    if a.worker:serve()
    else:run(a.dev,a.output or HERE/('steel_loaded.json' if a.loaded_only else 'steel_dev.json' if a.dev else 'steel.json'),a.loaded_only)
