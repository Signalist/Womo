"""Matched, real TCP transfers. 'live' executes fresh PDE trajectories on every request."""
import argparse
import json
import socket
import struct
import subprocess
import sys
from time import perf_counter,process_time
import numpy as np
from inputs import CACHE,HERE,TRANS,controls,rb_path,wake,wake_entries
from flow import raw_wake

HEAD=struct.Struct('!I')
MAX_BYTES=64*1024**2


def get(sock,n):
    b=bytearray(n)
    v=memoryview(b)
    while len(v):
        k=sock.recv_into(v)
        if not k:raise EOFError()
        v=v[k:]
    return b


def receive(sock):
    n=HEAD.unpack(get(sock,4))[0]
    if n>MAX_BYTES:raise ValueError('oversized flow payload')
    return get(sock,n)


def write(sock,data):
    view=memoryview(data).cast('B')
    sock.sendall(HEAD.pack(len(view)))
    if len(view):sock.sendall(view)


def score(kind,a):
    if kind=='wake':return raw_wake(a)
    if kind=='control':return np.array([.5*np.mean(np.square(v,dtype='f8')) for v in a])
    w=np.polynomial.legendre.leggauss(16)[1]/2
    return np.mean(a[:,0]*a[:,1],axis=1)@w


def winner(kind,vals):
    if kind=='wake':return int(np.argmax(np.abs(vals)))
    if kind=='control':return int(np.argmin(vals))
    return int(np.argmax(vals))


def library():
    data={}
    for c in wake_entries():
        for clip in c['clips']:
            k=f"{c['re']}_{clip['start']}"
            data['wake',k]=np.ascontiguousarray(wake(c,clip))
    by={}
    for r in controls():
        for j,s in enumerate(r['segments']):
            a=np.memmap(CACHE/s['local'],dtype='<f4',mode='r',shape=(800,*r['shape'][1:]))
            by.setdefault((r['re'],j),[]).append((r['frequency'],a[:,8:56,32:112]))
    for (re,j),arrays in by.items():
        data['control',f'{re}_{j}']=np.stack([a for _,a in sorted(arrays)])
    for env in range(3):
        with np.load(rb_path(env)) as f:
            a=f['fields'][:,-1,1:3]
        for j in range(8):
            data['convection',f'{env}_{4*j}']=a[4*j:4*j+4].copy()
    return data


def serve(live):
    if live:
        sys.path.insert(0,str(TRANS/'continuation/src'))
        from native_frontier import Resident
        from high_cases import case,REGIMES
        engine=Resident((48,36,1/192),*REGIMES[0])
    else:data=library()
    last={}
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0))
        listener.listen(1)
        print(listener.getsockname()[1],flush=True)
        conn,_=listener.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            while True:
                req=json.loads(receive(conn))
                if req==['stop']:return
                if req==['receipt']:
                    write(conn,json.dumps(last).encode())
                    continue
                kind,key,mode=req
                start=process_time()
                if live:
                    fields=[]
                    native=[]
                    for j in range(4):
                        _,y,d=engine.integrate(case(0,j),j,[2,4,8,12,16,24,32])
                        fields.append(y[-1,1:3])
                        native.append(d[-1,1])
                    x=np.stack(fields)
                else:x=data[kind,key]
                if mode=='full':
                    payload=x
                elif mode=='compact':payload=score(kind,x).astype('<f8')
                else:
                    vals=native if mode=='native' else score(kind,x)
                    payload=bytes([winner(kind,vals)])
                write(conn,payload)
                last=dict(cpu=process_time()-start)


def main(live):
    cmd=[sys.executable,__file__,'--worker']+(['--live'] if live else [])
    start=perf_counter()
    p=subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True)
    port=p.stdout.readline()
    if not port:raise RuntimeError('worker not ready')
    s=socket.create_connection(('127.0.0.1',int(port)),timeout=180)
    s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    init=perf_counter()-start
    observations=json.loads((HERE/'observations.json').read_text())
    tests=[]
    if not live:
        for c in observations['wake']:
            for clip in c['clips']:
                tests.append(('wake',f"{c['re']}_{clip['start']}",(40,64,128,2),clip['max_roi']))
        for re in sorted({r['re'] for r in observations['control']}):
            rr=[r for r in observations['control'] if r['re']==re]
            for j in range(2):
                tests.append(('control',f'{re}_{j}',(3,800,48,80),int(np.argmin([r['intervals'][j]['energy'] for r in rr]))))
    for c in observations['convection']:
        for g in c['groups']:
            if not live or (c['env']==0 and g['first']==0):
                tests.append(('convection',f"{c['env']}_{g['first']}",(4,2,32,16),g['projected']))
    rows=[]
    rng=np.random.default_rng(73017)
    for kind,key,shape,expected in tests:
        modes=['full','compact','hosted']+(['native'] if live else [])
        record={}
        for mode in rng.permutation(modes):
            query=json.dumps([kind,key,mode],separators=(',',':')).encode()
            t,cpu=perf_counter(),process_time()
            write(s,query)
            packet=receive(s)
            if mode=='full':
                x=np.frombuffer(packet,dtype=('<f8' if kind=='convection' else '<f4')).reshape(shape)
                w=winner(kind,score(kind,x))
            elif mode=='compact':
                w=winner(kind,np.frombuffer(packet,dtype='<f8'))
            else:w=packet[0]
            result=dict(seconds=perf_counter()-t,client_cpu=process_time()-cpu,sent=4+len(query),
                        received=4+len(packet),winner=w)
            if mode=='native':assert w==observations['convection'][0]['groups'][0]['native']
            else:assert w==expected,(kind,key,mode,w,expected)
            write(s,b'["receipt"]')
            result.update(worker_cpu=json.loads(receive(s))['cpu'])
            record[str(mode)]=result
        rows.append(dict(kind=kind,key=key,methods=record))
        if live:print('live verified',record,flush=True)
    write(s,b'["stop"]')
    s.close()
    assert p.wait(timeout=15)==0
    path=HERE/('live.json' if live else 'tcp.json')
    path.write_text(json.dumps(dict(host=socket.gethostname(),startup_s=init,rows=rows),allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--live',action='store_true')
    p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    if a.worker:serve(a.live)
    else:main(a.live)
