"""Exercise paired interfaces with actual Q1 solves in a separate socket service."""
import hashlib
import json
import multiprocessing as mp
import socket
import struct
from time import perf_counter
import numpy as np
from model import (ARMS, HERE, HIST, MASKS, THRESHOLDS, calibrate, crop, darcy, public_policy, save,
                   signature, volume)

LENGTH = dict(pooled=144,historical=148,selected=148,full=1024,hosted=1)

def receive(sock, size):
    chunks = bytearray()
    while len(chunks) < size:
        data = sock.recv(size-len(chunks))
        if not data:
            raise EOFError("Darcy provider closed its socket")
        chunks.extend(data)
    return bytes(chunks)

def make_tables(energy,scale,scores,arm,selected):
    start = perf_counter()
    idx = HIST if arm=='historical' else selected
    signals = [signature(arm,darcy.transform(energy,g),scale,idx) for g in range(8)]
    encode = perf_counter()-start
    policies, per_threshold = [], []
    for target in THRESHOLDS:
        start = perf_counter()
        policies.append(public_policy(signals,scores,target))
        per_threshold.append(perf_counter()-start)
    return policies, dict(signatures_s=encode, thresholds_s=per_threshold)

def provider(sock, parent_sock, telemetry, material, scale, selected, hosted):
    parent_sock.close()
    traces = []
    sock.sendall(b'R')
    while True:
        op, param = receive(sock,2)
        if op == 255:
            break
        if op == 254:
            installed = darcy.transform(material,param)
            sock.sendall(b'R')
            continue
        if op == 253:
            start = perf_counter()
            value,_ = darcy.solve(installed*np.where(MASKS[param],.18,1.))
            traces[-1][1] += perf_counter()-start
            sock.sendall(struct.pack('!i',int(darcy.quantize(value/scale))))
            continue
        arm = ARMS[op]
        start = perf_counter()
        _, energy = darcy.solve(installed)
        nominal = perf_counter()-start
        start = perf_counter()
        signal = signature(arm,energy,scale,HIST if arm=='historical' else selected)
        reduction = perf_counter()-start
        members = []
        member_s = 0.
        if arm == 'hosted':
            node = hosted[param][signal]
            while isinstance(node,tuple):
                action,children = node
                start = perf_counter()
                value,_ = darcy.solve(installed*np.where(MASKS[action],.18,1.))
                member_s += perf_counter()-start
                code = int(darcy.quantize(value/scale))
                members.append([action,code])
                node = children[code]
            payload = bytes([node])
        else:
            payload = signal
        traces.append([nominal,member_s,reduction,members])
        sock.sendall(payload)
    sock.close()
    telemetry.send(traces)
    telemetry.close()

def query(sock, arm, threshold_id, policy):
    """The online client gets only the target ID, public tree, and reply bytes."""
    start = perf_counter()
    sock.sendall(bytes([ARMS.index(arm), threshold_id]))
    payload = receive(sock,LENGTH[arm])
    path = []
    if arm == 'hosted':
        result = bool(payload[0])
    else:
        node = policy[payload]
        while isinstance(node,tuple):
            action,children = node
            sock.sendall(bytes([253,action]))
            code, = struct.unpack('!i',receive(sock,4))
            path.append([action,code])
            node = children[code]
        result = node
    online = perf_counter()-start
    return [result,path,2+2*len(path),len(payload)+4*len(path),online,
            hashlib.sha256(payload).hexdigest()[:16]]

def main():
    predfile = HERE/'predictions.json'
    pred = json.loads(predfile.read_text())
    ctx = mp.get_context('fork')
    rng = np.random.default_rng(209503)
    volumes = {name:volume(name) for name in ('berea','bei')}
    audit = darcy.Audit()
    out = []
    for row in pred['rows']:
        core,law,section = row['core'],row['law'],row['section']
        material,meta = crop(volumes[core],core,section,law)
        assert meta['sha256'] == row['sha256']
        scale,energy,scores,calibration_s = calibrate(material)
        np.testing.assert_allclose(scores,row['scores'],atol=1.e-12,rtol=0)
        setup = {}
        policies = {}
        for arm in ARMS:
            policies[arm],setup[arm] = make_tables(energy,scale,scores,arm,pred['selected'])
        start = perf_counter()
        sock,other = socket.socketpair()
        recv_trace,send_trace = ctx.Pipe(duplex=False)
        service = ctx.Process(target=provider,args=(other,sock,send_trace,material,scale,
                                                   pred['selected'],policies['hosted']))
        service.start()
        other.close()
        send_trace.close()
        assert receive(sock,1)==b'R'
        startup = perf_counter()-start
        records = []
        audited = []
        for g in range(8):
            ag = darcy.transform(material,g)
            audited.append([audit.score(ag)/row['scale'],
                            *[audit.score(ag*np.where(m,.18,1.))/row['scale'] for m in MASKS]])
            sock.sendall(bytes([254,g]))
            assert receive(sock,1)==b'R'
            for t,target in enumerate(THRESHOLDS):
                for arm in rng.permutation(ARMS).tolist():
                    rec = query(sock,arm,t,policies[arm][t])
                    if rec[0] != (max(audited[-1][1:])<=target):
                        raise ValueError(f'Incorrect physical decision in {core}/{law}/{section}/{g}/{t}/{arm}')
                    records.append([g,t,arm,*rec])
        sock.sendall(bytes([255,0]))
        traces = recv_trace.recv()
        service.join()
        assert service.exitcode == 0 and len(traces)==len(records)
        sock.close()
        recv_trace.close()
        for rec,(nominal_s,member_s,reduction_s,hosted_path) in zip(records,traces):
            g,t,arm = rec[:3]
            if arm == 'hosted':
                rec[4] = hosted_path
            assert [j for j,v in rec[4]]==row['modes'][arm]['paths'][t][g]
            rec.extend([nominal_s,member_s,reduction_s])
        out.append(dict(core=core,law=law,section=section,records=records,audited=audited,
                        audit_max_error=float(np.max(np.abs(np.array(audited)-np.column_stack(
                            (np.ones(8),row['scores']))))),startup_s=startup,calibration_s=calibration_s,mode_setup=setup))
        assert out[-1]['audit_max_error']<1.e-10
        if section%8==7:
            print(core,law,section,flush=True)
    save('deployments.json',dict(prediction_sha256=hashlib.sha256(predfile.read_bytes()).hexdigest(),
         fields=['orientation','threshold_id','arm','verdict','member_path','request_bytes','reply_bytes',
                 'online_s','payload_hash_prefix','nominal_s','member_s','reduce_s'], rows=out))

if __name__ == '__main__':
    main()
