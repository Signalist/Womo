"""Charge a real Darcy provider for solving, reducing and serving each decision."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import socket
import struct
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

import numpy as np

from aquifer_sources import windows
from aquifer_study import OUTPUT
from fixed_geometry import MASK, Plenum, nominal_field
from hit_packet import (audit, decode_half, decode_pressure, half_packet, hit_sums,
                        pressure_packet, release_ranks)
from local import COLS, M, N, Q
from pressure_gap import HERE, read
from read_one import ACTIVE, MENU, condition, fresh, label, policies, price, state
from read_one_pressure import regional_upper
from read_one_study import LOCK
from taper import GROUP, TOP

sys.path.append(str(HERE.parent/'fieldstudy'/'fluid'))
from serve_flows import HEAD, receive, write

ARMS=('coarse','local','material','field','hit','packet','half','hosted','combined','scan')
WARM=('local','field','hit','packet','half')
START,BUY,SUM,STATS,PREP,QUIT=range(6)
CONTROL=struct.Struct('!BBB')
SINGLE=struct.Struct('<d')
ANSWER=struct.Struct('<Bd')
INTEGER=struct.Struct('<I')
RESULT=HERE/'interface-timings.json.gz'
FIXED=json.loads(LOCK.read_text())['location']
GROUPS=GROUP.reshape(N,N)
REGIONS={g:np.s_[ys.min():ys.max()+1,COLS[g][0]:COLS[g][-1]+1] for g in ACTIVE
         for ys in [np.where((GROUPS==g)&TOP)[0]]}


def packed_coarse(row):
    nums=[row['mass'][g] for g in ACTIVE]+row['background'][:N-1]
    width=Q.bit_length()
    value=0
    for n in nums:
        value=(value<<width)|n
    return SINGLE.pack(row['rounding_l1'])+value.to_bytes((len(nums)*width+7)//8,'big')


def unpack_coarse(data):
    width=Q.bit_length()
    n=len(ACTIVE)+N-1
    assert len(data)==8+(n*width+7)//8
    value=int.from_bytes(data[8:],'big')
    nums=[(value>>(i*width))&((1<<width)-1) for i in reversed(range(n))]
    mass=[0]*len(COLS)
    for g,x in zip(ACTIVE,nums[:len(ACTIVE)],strict=True):
        mass[g]=x
    b=nums[len(ACTIVE):]+[Q-sum(nums),0]
    assert min(b)>=0 and sum(mass)+sum(b)==Q
    return dict(mass=mass,background=b,rounding_l1=SINGLE.unpack_from(data)[0])


def material_upper(mat):
    inv=1/mat
    base=inv.mean(axis=1)
    resistance=np.broadcast_to(base[:,None],(N,M)).copy()
    resistance[:,:-1]+=inv/N
    resistance[:N//2,1:]+=inv[:N//2]/N
    return 1/(1/base).mean(),1/(1/resistance).mean(axis=0)


def local_value(field,row,idx):
    g,c=MENU[idx]
    block=field[REGIONS[g]]
    total=block.sum()
    ratio=block[:,c-COLS[g][0]].sum()/total if total else 0.
    return int(np.floor(row['mass'][g]*ratio+.5))


def data_for(method,field):
    if method=='field':
        return field.astype('<f8',copy=False).tobytes()
    h=hit_sums(field)
    if method=='hit':
        return h.astype('<f8',copy=False).tobytes()
    if method=='packet':
        return pressure_packet(h)
    if method=='half':
        return half_packet(h)
    raise ValueError(method)


def maximize(upper,guard,solve):
    best,where=-np.inf,None
    for j in np.argsort(-upper,kind='stable'):
        if upper[j]+guard<best:
            break
        p=solve(int(j))
        if p>best:
            where,best=int(j),p
    return where,best


def serve():
    mats=[a/np.sqrt(a.min()*a.max()) for *_,a in windows()]
    solver=Plenum()
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0))
        listener.listen(1)
        print(listener.getsockname()[1],flush=True)
        sock,_=listener.accept()
        with sock:
            sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            totals=Counter()
            def solve(j):
                tick=process_time_ns()
                value=solver.pressure(mat*MASK[j])
                totals['member_ns']+=process_time_ns()-tick
                totals['members']+=1
                return value
            while True:
                raw=receive(sock)
                op,code,i=CONTROL.unpack(raw)
                if op==QUIT:
                    write(sock,b'')
                    break
                if op==STATS:
                    write(sock,json.dumps(totals).encode())
                    continue
                start=process_time_ns()
                if op in (PREP,START):
                    totals=Counter()
                    mat=mats[i]
                    arm=ARMS[code]
                    if arm not in ('scan','material') or op==PREP:
                        nominal,field=nominal_field(solver,mat)
                        totals['nominal_ns']=process_time_ns()-start
                        totals['nominals']=1
                    if op==PREP:
                        row=state(field)
                        body=b''
                    elif arm=='scan':
                        body=b''
                    elif arm=='material':
                        nom,up=material_upper(mat)
                        body=SINGLE.pack(nom)+up.astype('<f8').tobytes()
                    elif arm in ('local','coarse'):
                        row=state(field)
                        body=SINGLE.pack(nominal)+packed_coarse(row)
                    elif arm=='hosted':
                        where,value=maximize(nominal*(1+hit_sums(field)),1e-8*nominal,solve)
                        body=ANSWER.pack(where,value)
                    elif arm=='combined':
                        _,cap=material_upper(mat)
                        up=np.minimum(cap,nominal*(1+hit_sums(field)))
                        body=SINGLE.pack(nominal)+up.astype('<f8').tobytes()
                    else:
                        body=SINGLE.pack(nominal)+data_for(arm,field)
                elif op==BUY:
                    body=SINGLE.pack(solve(i))
                elif op==SUM:
                    arm=ARMS[code]
                    body=INTEGER.pack(local_value(field,row,i)) if arm=='local' else data_for(arm,field)
                else:
                    raise ValueError(op)
                totals['provider_ns']+=process_time_ns()-start
                write(sock,body)


class Client:
    def __init__(self,sock):
        self.socket=sock
        self.reset()

    def reset(self):
        self.tx=self.rx=self.calls=0

    def call(self,op,method='coarse',i=0):
        request=CONTROL.pack(op,ARMS.index(method),i)
        write(self.socket,request)
        packet=receive(self.socket)
        self.tx+=HEAD.size+len(request)
        self.rx+=HEAD.size+len(packet)
        self.calls+=1
        return packet

    def deploy(self,method,i,expected,idx):
        self.reset()
        wall,cpu=perf_counter_ns(),process_time_ns()
        body=self.call(START,method,i)
        def remote(j):
            return SINGLE.unpack(self.call(BUY,method,j))[0]
        if method=='hosted':
            winner,value=ANSWER.unpack(body)
        elif method=='scan':
            ps=[remote(j) for j in range(M)]
            winner=int(np.argmax(ps))
            value=ps[winner]
        else:
            nom=SINGLE.unpack_from(body)[0]
            data=body[SINGLE.size:]
            guard=1e-8
            if method in ('local','coarse'):
                row=unpack_coarse(data)
                # A public certificate cache supplies the previously priced location.
                # Its construction and the correspondence check are measured separately.
                if method=='local' and idx is not None:
                    answer=INTEGER.unpack(self.call(SUM,method,idx))[0]
                    row=condition(row,MENU[idx],answer)
                up,guard=regional_upper(row)
                up=nom*up
            elif method=='field':
                field=np.frombuffer(data,dtype='<f8').reshape(N,N)
                up=nom*(1+hit_sums(field))
            elif method in ('material','combined'):
                up=np.frombuffer(data,dtype='<f8')
            else:
                if method=='packet':
                    _,h=decode_pressure(data)
                elif method=='half':
                    _,h=decode_half(data)
                else:
                    h=np.frombuffer(data,dtype='<f8')
                up=nom*(1+h)
            winner,value=maximize(up,guard*nom,remote)
        elapsed=perf_counter_ns()-wall
        client_ns=process_time_ns()-cpu
        counts=dict(tx=self.tx,rx=self.rx,trips=self.calls)
        numbers=json.loads(self.call(STATS))
        reference=expected['physical']
        for a,n in zip(('head','flow'),reference['nominal'],strict=True):
            scores=reference[a]
            assert abs(value/n-max(scores))<=1e-8 and max(scores)-scores[winner]<=1e-8
        members=numbers.get('members',0)
        if method in ('local','coarse','field','hit','hosted'):
            key={'local':'priced','coarse':'coarse'}.get(method,'full')
            assert reference[key]==members
        return dict(arm=method,window=i,winner=winner,pressure=value,elapsed_ns=elapsed,
                    client_ns=client_ns,**counts,**numbers)

    def hot(self,i,expected,rng):
        self.call(PREP,'local',i)
        selected=expected['selections'].get('priced',FIXED)
        result=[]
        for rep in range(3):
            for method in rng.sample(WARM,len(WARM)):
                self.reset()
                start=perf_counter_ns()
                response=self.call(SUM,method,selected)
                elapsed=perf_counter_ns()-start
                result.append(dict(window=i,arm=method,rep=rep,elapsed_ns=elapsed,tx=self.tx,rx=self.rx))
                if method=='local' and expected['selections']:
                    assert INTEGER.unpack(response)[0]==expected['reads'][str(selected)]['value']
        return result


def benchmark(path,smoke):
    start=perf_counter_ns()
    worker=subprocess.Popen([sys.executable,__file__,'serve'],stdout=subprocess.PIPE,text=True)
    rng=random.Random(81723)
    cold,hot=[],[]
    try:
        with socket.create_connection(('127.0.0.1',int(worker.stdout.readline())),timeout=60) as sock:
            sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            client=Client(sock)
            startup_ns=perf_counter_ns()-start
            known=read(OUTPUT.name)
            indices=[0,72] if smoke else list(range(len(known)))
            for rep in range(1 if smoke else 3):
                for i in rng.sample(indices,len(indices)):
                    for method in rng.sample(ARMS,len(ARMS)):
                        r=client.deploy(method,i,known[i],known[i]['selections'].get('priced'))
                        cold.append(dict(rep=rep,**r))
            for i in indices:
                hot.extend(client.hot(i,known[i],rng))
            client.call(QUIT)
        assert worker.wait(timeout=15)==0
    finally:
        if worker.poll() is None:
            worker.terminate()
            worker.wait()
    solver=Plenum()
    accuracy=[]
    for i,(*_,a) in enumerate(windows()):
        if i not in indices:
            continue
        _,field=nominal_field(solver,a/np.sqrt(a.min()*a.max()))
        h=hit_sums(field)
        np.testing.assert_allclose(h,((MASK<1)*field).sum(axis=(1,2)),rtol=1e-14,atol=1e-14)
        row=state(field)
        decoded=unpack_coarse(packed_coarse(row))
        assert row==decoded and all(row[k]==known[i]['row'][k] for k in ('mass','background'))
        tick=process_time_ns()
        cert=fresh(decoded)
        bounds,_=price(decoded,cert)
        choice=policies(decoded,cert['joint'])['priced'] if label(bounds)=='fail' else None
        decision_ns=process_time_ns()-tick
        assert choice==known[i]['selections'].get('priced') and bounds==known[i]['bounds']
        accuracy.append(dict(window=i,decision_ns=decision_ns,**audit(h,field)))
    total=sum(r.get('members',0)+r.get('nominals',0) for r in cold)+2*len(indices)
    assert total<100000 and (perf_counter_ns()-start)/1e9<600
    result=dict(ranks=release_ranks(),startup_ns=startup_ns,elapsed_ns=perf_counter_ns()-start,
                window_count=len(indices),solves=total,coarse_LPs=(M+1)*len(indices),cold=cold,hot=hot,accuracy=accuracy)
    tmp=path.with_suffix('.part')
    tmp.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    tmp.replace(path)
    print('windows',len(indices),'actual solves',total,'seconds',round(result['elapsed_ns']/1e9,3))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['serve','run','smoke'])
    p.add_argument('--out',type=Path,default=RESULT)
    args=p.parse_args()
    if args.mode=='serve':
        serve()
    else:
        if args.mode=='smoke' and args.out==RESULT:
            p.error('choose a separate smoke output file')
        benchmark(args.out,args.mode=='smoke')
