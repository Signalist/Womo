"""Run randomized client/worker deployments, including genuine stopped searches."""
import argparse
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
from time import perf_counter,process_time

import numpy as np
from audit import accepted,risk
from server import START,BUY,HOST,RECEIPT,PING,STOP,HEADER,send,recv,unpacked,caps,decide
from transport import Transport
from volumes import HERE,NAMES,masks,tickets,volume

ARMS=('full','compact','router','hosted','scalar')


class Client:
    def __init__(self):
        started=perf_counter()
        self.worker=subprocess.Popen([sys.executable,str(HERE/'server.py')],stdout=subprocess.PIPE,text=True)
        port=self.worker.stdout.readline()
        if not port:raise RuntimeError('solver service failed before ready')
        self.s=socket.create_connection(('127.0.0.1',int(port)),timeout=90)
        self.s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        self.startup=perf_counter()-started
        self.sent=self.received=self.calls=0
        t=perf_counter()
        times=[]
        for size in [0,65536,262144]*9:
            tick=perf_counter()
            assert len(self.rpc(PING,struct.pack('!I',size)))==size
            times.append(perf_counter()-tick)
        rtt=float(np.median(times[::3]))
        rate=262144/max(float(np.median(times[2::3]))-rtt,1e-7)
        self.calibration=dict(rtt_ms=rtt*1000,bytes_per_s=rate,seconds=perf_counter()-t,
                              sent=self.sent,received=self.received)
        t=perf_counter()
        self.net=Transport(20)
        self.images={name:volume(name) for name in NAMES}
        self.client_load=perf_counter()-t

    def rpc(self,op,body):
        send(self.s,op,body)
        code,data=recv(self.s)
        assert code==op
        self.sent+=HEADER.size+len(body)
        self.received+=HEADER.size+len(data)
        self.calls+=1
        return data

    def run(self,name,origin,method,threshold):
        fmt=method
        if method=='router':
            # Fixed public catalogue, 2N endpoint numbers; identical framing.
            gain=8*(self.net.nodes-16)/self.calibration['bytes_per_s']
            fmt='compact' if gain>.0005 else 'full'
        req=dict(name=name,origin=origin,mode=fmt)
        def encode():return json.dumps(req,separators=(',',':')).encode()
        if method in ('hosted','scalar'):
            req['threshold']=threshold
            yes=self.rpc(HOST,encode())[0]
            return (None if yes==2 else bool(yes)),None,fmt
        setup=self.rpc(START,encode())
        if fmt=='full':
            lib=self.net.materials(masks(self.images[name],origin,20),name)
            initial=caps(self.net,lib)
        else:initial=unpacked(setup)
        def buy(j):
            payload=unpacked(self.rpc(BUY,bytes([j])))
            if fmt=='full':return self.net.brackets(payload,lib[j],lib)
            return np.split(payload,2)
        yes,diag=decide(name,threshold,initial,buy)
        return yes,diag,fmt

    def deploy(self,name,group,method,threshold):
        self.sent=self.received=self.calls=0
        started,cpu=perf_counter(),process_time()
        trace=[]
        for origin in group:
            yes,diag,fmt=self.run(name,origin,method,threshold)
            trace.append(dict(origin=origin,yes=yes,diag=diag,fmt=fmt))
            if yes:break
        row=dict(seconds=perf_counter()-started,client_cpu=process_time()-cpu,
                 sent=self.sent,received=self.received,calls=self.calls)
        diagnostics=json.loads(self.rpc(RECEIPT,b''))
        assert len(trace)==len(diagnostics['receipts'])
        for rec,server in zip(trace,diagnostics['receipts']):
            if rec['diag'] is None:rec['diag']=server
            assert rec['diag']['ids']==server['ids']
        return dict(**row,worker_cpu=diagnostics['cpu'],trace=trace)

    def close(self):
        try:self.rpc(STOP,b'')
        finally:
            self.s.close()
            if self.worker.wait(timeout=10)!=0:raise RuntimeError('service exited abnormally')


def stage(client,items,name,threshold,rng,outfile,reference):
    rows=[]
    for group in items:
        methods={}
        for key in rng.permutation(ARMS):
            r=client.deploy(name,group,str(key),threshold)
            for obs in r['trace']:
                scores=reference[tuple(obs['origin'])]
                assert obs['yes']==accepted(risk(scores,name),name,threshold)
                l,h=np.asarray(obs['diag']['lo']),np.asarray(obs['diag']['hi'])
                assert np.all(l<=scores+2e-9) and np.all(scores<=h+2e-9) and np.all(l<=h+1e-10)
            methods[str(key)]=r
        base=methods['full']['trace']
        for arm,r in methods.items():
            assert [x['yes'] for x in base]==[x['yes'] for x in r['trace']]
            if arm!='scalar':
                assert [x['diag']['ids'] for x in base]==[x['diag']['ids'] for x in r['trace']]
        rows.append(methods)
    outfile.write_text(json.dumps(rows,allow_nan=False)+'\n')


PUBLISHED={'fiber':.21,'nmc':.368/2.99,'graphite':.388/5.47,'berea':1/25.22}


def main(folder,published=False,reference_path=HERE/'audit.json'):
    folder.mkdir(parents=True,exist_ok=True)
    audit=json.loads(reference_path.read_text())
    pilot=json.loads((HERE/'pilot.json').read_text())
    c=Client()
    try:
        (folder/'environment.json').write_text(json.dumps(dict(host=socket.gethostname(),client_pid=__import__('os').getpid(),
              worker_pid=c.worker.pid,worker_startup=c.startup,client_load=c.client_load,link=c.calibration),indent=2)+'\n')
        for i,name in enumerate(NAMES):
            observations=audit[name]['rows']
            lookup={tuple(r['origin']):np.array(r['scores']) for r in observations}
            origins=tickets(name,c.images[name].shape)[4:28]
            assert list(lookup)==origins
            for kind,step in [('locations',1),('searches',3)]:
                path=folder/(name+'_'+kind+'.json')
                if path.exists():continue
                groups=[origins[j:j+step] for j in range(0,len(origins),step)]
                stage(c,groups,name,PUBLISHED[name] if published else pilot[name]['threshold'],np.random.default_rng(72841+10*i+step),path,lookup)
                print(name,kind,len(groups),flush=True)
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=HERE/'runs')
    p.add_argument('--published',action='store_true')
    p.add_argument('--reference',type=Path,default=HERE/'audit.json')
    args=p.parse_args()
    main(args.output,args.published,args.reference)
