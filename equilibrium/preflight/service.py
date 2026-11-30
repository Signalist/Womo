"""Source-local provider and client, communicating only serialized records."""
import socket
import struct
from time import perf_counter,sleep
import numpy as np

from select_record import Choice, CataloguePlan, PATTERNS, decode, select
from qualify import field,risk

HEADER=struct.Struct('!ii')  # source/format id and payload length
OP={'full':-2,'region':-3,'project':-4}
FIELDS={v:k for k,v in OP.items()}


def time_choice(maps,ny,scope,rate,allowance=.0005,releases=1):
    if releases<1 or not np.isfinite(allowance) or allowance<0 or np.isnan(rate) or rate<=0:
        raise ValueError('Invalid time service inputs.')
    e=maps.shape[1]
    full=Choice('full',e)
    if 8*e/rate<=allowance or np.isinf(rate):
        return full,0.
    start=perf_counter()
    alt=select(maps,ny,scope=scope,epsilon=0)
    planning=perf_counter()-start
    setup=0 if alt.layout is None else len(alt.layout.codes)
    benefit=releases*(8*(e-alt.values)/rate-allowance)-setup/rate-planning
    return (alt if benefit>0 else full),planning


def choose(maps,ny,scope,rule,rate):
    if rule=='time':
        return time_choice(maps,ny,scope,rate)[0]
    if rule=='full':
        return Choice('full',maps.shape[1])
    if rule=='lossless':
        return select(maps,ny,scope=scope,epsilon=0)
    if rule=='tolerance':
        return select(maps,ny,scope=scope,epsilon=.1)
    if rule=='cap':
        return select(maps,ny,scope=scope,cap=maps.shape[1]//2)
    if rule=='pair':
        # Constant public layout: horizontal pairs in raster order.
        code=np.flatnonzero((PATTERNS==[0,0,1,1]).all(1))[0]
        p=CataloguePlan(maps,ny)
        layout=p._layout(np.full(len(p.d),code,dtype=np.uint8))
        return Choice('region',layout.count,layout)
    raise ValueError(rule)


class Wire:
    def __init__(self,rate):
        self.tx,self.rx=socket.socketpair()
        self.rate=rate
        self.bytes=0
        self.packets=0

    def exchange(self,identifier,data):
        start=perf_counter()
        packet=HEADER.pack(identifier,len(data))+data
        # Interleave local writes/reads so larger user arrays do not fill a socket.
        out=bytearray()
        for first in range(0,len(packet),32768):
            chunk=packet[first:first+32768]
            self.tx.sendall(chunk)
            while len(out)<first+len(chunk):
                out.extend(self.rx.recv(first+len(chunk)-len(out)))
        key,n=HEADER.unpack_from(out)
        body=memoryview(out)[HEADER.size:]
        assert len(body)==n
        self.bytes+=len(packet)
        self.packets+=1
        delay=len(packet)/self.rate-(perf_counter()-start)
        if delay>0:
            sleep(delay)
        return key,body

    def close(self):
        self.tx.close()
        self.rx.close()


def source_packet(cat,source,young,inv,kind,layout):
    """No target threshold, score, ordering or client history enters the provider."""
    w=field(cat,source)
    energy=w.primal*source
    if kind=='project':
        record=np.r_[young@(energy/source),inv@(energy*source)]
    elif kind=='region':
        record=np.bincount(layout.index,weights=energy,minlength=layout.count)
    else:
        record=energy
    return np.r_[w.work,w.resid,record].astype('<f8',copy=False).tobytes()


class ServiceJudge:
    def __init__(self,choice,ny,wire):
        self.choice,self.wire=choice,wire
        codes=b'' if choice.layout is None else choice.layout.codes.tobytes()
        opcode,body=wire.exchange(OP[choice.kind],codes)
        self.provider_kind=FIELDS[opcode]
        self.provider_layout=decode(np.frombuffer(body,dtype=np.uint8),ny,0.) if body else None
        self.memory=[]
        self.last_initial=None
        self.last_visited=[]

    def bounds(self,packet,source,young,inv,scale):
        values=np.frombuffer(packet,dtype='<f8')
        work,resid=values[:2]
        energy=values[2:]
        p=self.choice.layout
        if self.choice.kind=='project':
            den,dual=np.split(energy,2)
        elif p is None:
            den=young@(energy/source)
            dual=inv@(energy*source)
        elif p.log_error==0:
            den=young[:,p.reps]@(energy/source[p.reps])
            dual=inv[:,p.reps]@(energy*source[p.reps])
        else:
            ratios=(young/source)[:,p.order]
            den=np.maximum.reduceat(ratios,p.starts,axis=1)@energy
            dual=(1/np.minimum.reduceat(ratios,p.starts,axis=1))@energy
        return work**2/den*(1-1e-10)-1e-11,(np.sqrt(dual)*(1+1e-10)+resid*scale)**2+1e-11

    def check(self,cat,rho,k,target,order,nominal=False,diagnostic=False):
        if self.choice.kind=='project' and self.memory:
            raise ValueError('Target contractions cannot be reused for a new design.')
        base=1e-9+(1-1e-9)*rho**3
        young=cat.maps*base
        inv=1/young
        scale=np.sqrt(inv.max(1)/cat.lam)
        n=len(young)
        lo,hi=np.zeros(n),np.full(n,np.inf)
        pending=np.ones(n,bool)
        records=[]
        ids=[]
        def add(packet,source):
            l,h=self.bounds(packet,source,young,inv,scale)
            np.maximum(l,lo,out=lo)
            np.minimum(h,hi,out=hi)
        def buy(j):
            source=base if j<0 else young[j]
            data=source_packet(cat,source,young,inv,self.provider_kind,self.provider_layout)
            ident,packet=self.wire.exchange(j,data)
            assert len(packet)==8*(self.choice.values+2)
            # Material/source identifiers are public; only the packet carries response data.
            public_source=base if ident<0 else young[ident]
            add(packet,public_source)
            records.append((packet,public_source.copy()))
        for packet,source in self.memory:
            add(packet,source)
        if nominal:
            buy(-1)
            if diagnostic:
                self.last_initial=(lo.copy(),hi.copy())
        while risk(lo,k)<=target<risk(hi,k) and pending.any():
            j=int(order[0]) if not nominal and not ids else int(np.argmax(np.where(pending,hi,-np.inf)))
            buy(j)
            pending[j]=False
            ids.append(j)
        self.memory=(self.memory+records)[-6:]
        self.last_visited=ids
        answer=None if risk(lo,k)<=target<risk(hi,k) else risk(hi,k)<=target
        return answer,lo,hi
