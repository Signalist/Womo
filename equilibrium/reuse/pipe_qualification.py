"""Test an exact energy return against published all-junction design acceptance."""
import csv
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time
from urllib.request import urlopen
from zipfile import ZipFile

import networkx as nx
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import root

from pressure_gap import HERE

ROOT=HERE.parents[1]
CACHE=ROOT/'.cache'/'pipe-benchmark'
WHEEL='wntr-1.3.2-cp312-cp312-manylinux2014_x86_64.whl'
WHEEL_HASH='d837f05a899ccc33beaea5035500150e5ad96d070954929f506d19cf56b15972'
INPUT='https://www.exeter.ac.uk/v8media/universityofexeter/emps/research/cws/downloads/hanoi.inp'
INPUT_HASH='2d3ba8ada3cd566a7a7fa515ee55931f9bd7576fb52fad6094c70cc7bc6b77fe'
SIZES=(12,16,20,24,30,40)
EXP=1.852


def inputs():
    CACHE.mkdir(exist_ok=True,parents=True)
    path=CACHE/'hanoi.inp'
    if not path.exists():
        with urlopen(INPUT,timeout=30) as stream:
            data=stream.read()
        assert sha256(data).hexdigest()==INPUT_HASH
        path.write_bytes(data)
    assert sha256(path.read_bytes()).hexdigest()==INPUT_HASH
    wheel=ROOT/'.cache'/'pipe-toolkit'/WHEEL
    if not wheel.exists():
        with urlopen('https://pypi.org/pypi/wntr/1.3.2/json',timeout=30) as stream:
            asset=next(u for u in json.load(stream)['urls'] if u['filename']==WHEEL)
        assert asset['digests']['sha256']==WHEEL_HASH
        with urlopen(asset['url'],timeout=30) as stream:
            data=stream.read()
        assert sha256(data).hexdigest()==WHEEL_HASH
        wheel.parent.mkdir(parents=True,exist_ok=True)
        wheel.write_bytes(data)
    assert sha256(wheel.read_bytes()).hexdigest()==WHEEL_HASH
    lib=CACHE/'libepanet22.so'
    with ZipFile(wheel) as z:
        lib.write_bytes(z.read('wntr/epanet/libepanet/linux-x64/libepanet22.so'))
    return path,lib


class Toolkit:
    def __init__(self,path,lib):
        self.lib=ct.CDLL(str(lib))
        self.handle=ct.c_void_p()
        assert self.lib.EN_createproject(ct.byref(self.handle))==0
        self.call('open',bytes(path),b'/dev/null',b'')
        self.call('setoption',1,ct.c_double(1e-5))

    def call(self,func,*args):
        err=getattr(self.lib,'EN_'+func)(self.handle,*args)
        if err and not (func=='runH' and err==6):
            raise RuntimeError(f'EPANET {func} returned {err}')

    def result(self,dims,with_flow=True):
        for i,d in enumerate(dims,1):
            self.call('setlinkvalue',i,0,ct.c_double(d*25.4))
        self.call('openH')
        self.call('initH',10)
        self.call('runH',ct.byref(ct.c_long()))
        def vector(func,code,n):
            out=[]
            for i in range(1,n+1):
                v=ct.c_double()
                self.call(func,i,code,ct.byref(v))
                out.append(v.value)
            return np.asarray(out)
        head=vector('getnodevalue',10,31)
        flow=vector('getlinkvalue',8,34) if with_flow else None
        self.call('closeH')
        return head,flow

    def close(self):
        self.call('close')
        self.call('deleteproject')


def sections_from(path):
    sections={}
    for line in path.read_text().splitlines():
        fields=line.split(';')[0].split()
        if fields and fields[0].startswith('['):
            part=sections.setdefault(fields[0],[])
        elif fields:
            part.append(fields)
    return sections


class Cycles:
    def __init__(self,path):
        sections=sections_from(path)
        nodes=sections['[JUNCTIONS]']
        pipes=sections['[PIPES]']
        assert [int(x[0]) for x in nodes]==list(range(2,33))
        assert all(float(x[1])==0 for x in nodes)
        reservoir,=sections['[RESERVOIRS]']
        assert reservoir[0]=='1' and float(reservoir[1])==100
        self.q=np.array([float(x[2]) for x in nodes])
        assert [int(x[0]) for x in pipes]==list(range(1,35))
        self.inc=np.zeros((31,34))
        graph=nx.Graph()
        for j,p in enumerate(pipes):
            u,v=int(p[1]),int(p[2])
            graph.add_edge(u,v,link=j)
            if u!=1:
                self.inc[u-2,j]=-1
            if v!=1:
                self.inc[v-2,j]=1
            assert float(p[6])==0 and p[7].lower()=='open'
        self.bridges=[]
        parent=1
        bridge_edges={frozenset(e) for e in nx.bridges(graph)}
        for u,v in nx.edge_dfs(graph,source=1):
            if u!=parent or frozenset((u,v)) not in bridge_edges:
                break
            cut=graph.copy()
            cut.remove_edge(u,v)
            downstream=nx.node_connected_component(cut,v)
            self.bridges.append((graph[u][v]['link'],sum(self.q[node-2] for node in downstream)))
            parent=v
        self.f0=np.linalg.lstsq(self.inc,self.q,rcond=None)[0]
        self.cycles=null_space(self.inc)
        assert self.cycles.shape==(34,3)
        self.coeff=np.array([4.727*float(p[3])/float(p[5])**EXP/101.94**EXP for p in pipes])

    def result(self,dims):
        r=self.coeff/(np.asarray(dims)/12)**4.871
        def loss(f):
            return r*f*np.abs(f)**(EXP-1)
        def balance(z):
            return self.cycles.T@loss(self.f0+self.cycles@z)
        def jac(z):
            f=self.f0+self.cycles@z
            return self.cycles.T@((EXP*r*np.abs(f)**(EXP-1))[:,None]*self.cycles)
        sol=root(balance,np.zeros(3),jac=jac,tol=1e-11)
        flow=self.f0+self.cycles@sol.x
        drops=loss(flow)
        assert np.max(np.abs(balance(sol.x)))<1e-7
        drop=np.linalg.lstsq(self.inc.T,drops,rcond=None)[0]
        bridge=sum(r[j]*f**EXP for j,f in self.bridges)
        return 100-drop,flow,np.sum(flow*drops),100-bridge


def bank():
    for d in SIZES:
        yield 'uniform',0,(d,)*34
    for a,b in zip(SIZES,SIZES[1:]):
        for j in range(1,34):
            sizes=(b,)*j+(a,)*(34-j)
            yield 'forward',j,sizes
            yield 'reverse',j,sizes[::-1]


def main():
    path,lib=inputs()
    begin,w=process_time(),perf_counter()
    graph=Cycles(path)
    toolkit=Toolkit(path,lib)
    out=[]
    seen=set()
    try:
        for order,j,d in bank():
            assert d not in seen
            seen.add(d)
            h,f=toolkit.result(d)
            h2,f2,work,bridge=graph.result(d)
            err=np.max(np.abs(h-h2))
            assert np.allclose(h,h2,atol=1e-5,rtol=1e-6),(err, min(h),min(h2))
            assert np.allclose(f,f2,atol=1e-3,rtol=1e-6)
            assert np.max(np.abs(graph.inc@f-graph.q))<1e-4
            mean=100-work/sum(graph.q)
            assert abs(mean-np.average(h,weights=graph.q))<1e-5
            assert min(h)<=min(mean,bridge)+1e-5 and (min(h)>=30)==(min(h2)>=30)
            if order=='uniform':
                if d[0]==SIZES[0]:
                    reference=h2
                prediction=100-(100-reference)*(SIZES[0]/d[0])**4.871
                assert np.max(abs(prediction-h))<1e-5
            out.append(dict(order=order,upgraded=j,small=min(d),large=max(d),min_head_m=float(min(h)),
                            energy_mean_m=mean,bridge_head_m=bridge,head_error_m=err,qualified=int(min(h)>=30)))
    finally:
        toolkit.close()
    assert len(out)==336 and process_time()-begin<90
    with (HERE/'pipe-qualification.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(out[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
    print(len(out),'designs;',len(graph.bridges),'initial bridges; CPU',process_time()-begin,'wall',perf_counter()-w)


if __name__=='__main__':
    main()
