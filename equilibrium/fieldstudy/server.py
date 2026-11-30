"""Private loopback RPC service. Payloads are bounded, numeric, and pickle-free."""
import json
import socket
import struct
from time import process_time
import numpy as np
from transport import Transport
from volumes import NAMES,masks,volume
from audit import risk

HEADER=struct.Struct('!BI')
START,BUY,HOST,RECEIPT,PING,STOP=range(6)


def exact(sock,n):
    buf=bytearray(n)
    v=memoryview(buf)
    while len(v):
        count=sock.recv_into(v)
        if count==0:raise EOFError('socket closed mid-frame')
        v=v[count:]
    return buf


def recv(sock):
    cmd,n=HEADER.unpack(exact(sock,HEADER.size))
    if n>2**21:raise ValueError('oversized frame')
    return cmd,exact(sock,n)


def send(sock,cmd,body):
    sock.sendall(HEADER.pack(cmd,len(body))+body)


def packed(a):
    return np.asarray(a,dtype='<f8').tobytes()


def unpacked(b):
    return np.frombuffer(b,dtype='<f8')


def caps(net,lib):
    test=np.ones((net.n,net.n,net.n))*np.linspace(0.,1.,net.n)[:,None,None]
    cell=test.ravel()
    return (lib@((cell[net.a]-cell[net.b])**2))*net.scale*(1+2e-8)+1e-12


def decide(name,threshold,upper,buy):
    n=len(upper)
    lo,hi=np.zeros(n),upper.copy()
    pending=np.ones(n,dtype=bool)
    ids=[]
    while True:
        lower,upperrisk=risk(lo,name),risk(hi,name)
        if name=='fiber':
            yes=True if upperrisk<=threshold else False if lower>threshold else None
        else:
            yes=True if lower>=threshold else False if upperrisk<threshold else None
        if yes is not None or not pending.any():break
        remaining=np.flatnonzero(pending)
        if name=='fiber':
            j=remaining[np.argmax(hi[remaining])]
        else:
            j=remaining[np.lexsort((remaining,hi[remaining],lo[remaining]))[0]]
        l,h=buy(int(j))
        lo=np.maximum(lo,l)
        hi=np.minimum(hi,h)
        pending[j]=False
        ids.append(int(j))
    return yes,dict(ids=ids,lo=lo.tolist(),hi=hi.tolist())


class Engine:
    def __init__(self):
        self.images={name:volume(name) for name in NAMES}
        self.net=Transport(20)
        self.receipts=[]
        self.cpu=0.

    def start(self,name,origin,mode):
        self.name,self.mode=name,mode
        self.cubes=masks(self.images[name],origin,self.net.n)
        self.lib=None if mode=='full' else self.net.materials(self.cubes,name)
        self.ids=[]
        return b'' if self.lib is None else packed(caps(self.net,self.lib))

    def buy(self,j):
        self.ids.append(j)
        g=self.net.materials(self.cubes[j:j+1],self.name)[0] if self.lib is None else self.lib[j]
        v=self.net.solve(g)
        if self.mode=='full':return packed(v)
        if self.mode=='scalar':
            lo,hi=self.net.brackets(v,g,g[None,:])
            l=np.zeros(len(self.lib))
            h=np.full(len(self.lib),np.inf)
            l[j],h[j]=lo[0],hi[0]
            return l,h
        return self.net.brackets(v,g,self.lib)

    def handle(self,op,body):
        if op==PING:return bytes(struct.unpack('!I',body)[0])
        if op==RECEIPT:
            out=dict(cpu=self.cpu,receipts=self.receipts)
            self.cpu,self.receipts=0.,[]
            return json.dumps(out,allow_nan=False).encode()
        t=process_time()
        if op in (START,HOST):
            req=json.loads(body)
            if req['name'] not in NAMES:raise ValueError('unknown material')
            setup=self.start(req['name'],req['origin'],req['mode'])
            if op==START:
                self.receipts.append(dict(ids=self.ids))
                out=setup
            else:
                yes,diagnostic=decide(self.name,req['threshold'],unpacked(setup),self.buy)
                self.receipts.append(diagnostic)
                out=bytes([2 if yes is None else int(yes)])
        elif op==BUY:
            j=body[0]
            if len(body)!=1 or j>=8:raise ValueError('invalid source')
            ans=self.buy(j)
            out=ans if self.mode=='full' else packed(np.concatenate(ans))
        else:raise ValueError('unknown command')
        self.cpu+=process_time()-t
        return out


def serve():
    engine=Engine()
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0))
        listener.listen(1)
        print(listener.getsockname()[1],flush=True)
        conn,_=listener.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            while True:
                cmd,b=recv(conn)
                if cmd==STOP:
                    send(conn,cmd,b'')
                    return
                send(conn,cmd,engine.handle(cmd,b))


if __name__=='__main__':serve()
