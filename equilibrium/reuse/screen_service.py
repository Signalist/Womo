"""Time actual local service messages, with live pressure verification for unresolved caps."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from socket import AF_UNIX, SHUT_WR, SOCK_SEQPACKET, socketpair
from statistics import median
from time import perf_counter_ns, process_time

import numpy as np

from fixed_geometry import nominal_field
from mild_screen import CAPS, MAX_VALUES, STRENGTHS, TRUTH, decode_tagged, pack, tagged_packet, unpack
from pair_transfer import Plenum
from pleasant_pressure_selection import table
from pressure_gap import read
from pressure_summary import HERE, HIT_MASKS, M, asset_records
from unequal_screen import GUARD, screen

OUT = HERE / "screen-service.csv"
FIRST = HERE / "screen-service-first.csv"
ORDER = (2, 0, 3, 1)
ARMS = ("fixed", "tagged", "sequential", "batch")
FIRST_ARMS = ("fixed_first", "tagged_first", "sequential", "batch")
BITS = 16


def bytes_from_bits(bits):
    padding = (-len(bits)) % 8
    return (int(bits, 2) << padding).to_bytes((len(bits)+padding)//8, "big")


def bits_from_bytes(payload):
    return f"{int.from_bytes(payload, 'big'):0{8*len(payload)}b}"


def decode(payload, arm):
    contents = bits_from_bytes(payload)
    if arm == "fixed":
        assert len(payload) == 4
        (lo, _), (_, hi) = unpack(contents, MAX_VALUES, BITS)
        return lo, hi
    tag = int(contents[:2], 2)
    length = 2+BITS*(2 if tag == 2 else 1)
    assert tag in (0, 1, 2) and len(payload) == (length+7)//8
    assert set(contents[length:]) <= {"0"}
    return decode_tagged(contents[:length], BITS)


class PressureSession:
    def __init__(self, engine, material, beta):
        self.engine, self.material, self.beta = engine, material, beta
        self.nominal, energy = nominal_field(engine, material)
        self.hits = np.sum(HIT_MASKS*energy, axis=(1, 2))
        self.weight = beta/(1-beta)
        self.lo = 1/(1-beta*self.hits)-GUARD
        self.hi = 1+self.weight*self.hits+GUARD
        self.solved = {}

    def report(self, arm):
        data = (tagged_packet(self.hits, self.beta, BITS) if arm == "tagged"
                else pack([max(self.beta*self.hits), max(self.weight*self.hits)], MAX_VALUES, BITS))
        return bytes_from_bits(data)

    def answer(self, cap):
        while True:
            if max(self.lo) > cap:
                return 0
            j = int(np.argmax(self.hi))
            if self.hi[j] <= cap:
                return 1
            altered = self.material*(1-self.beta[j]*HIT_MASKS[j])
            pressure = self.engine.pressure(altered)/self.nominal
            assert self.lo[j]-GUARD <= pressure <= self.hi[j]+GUARD
            assert j not in self.solved
            self.solved[j] = pressure
            self.lo[j] = self.hi[j] = pressure


def worker(channel, engine, material, beta, arm):
    with channel:
        session = PressureSession(engine, material, beta)
        if arm in ("fixed", "tagged"):
            channel.sendall(session.report(arm))
        if arm.endswith("_first"):
            request = channel.recv(64)
            assert len(request) == 1 and request[0] < len(CAPS)
            verdict = bytes([session.answer(CAPS[request[0]])])
            channel.sendall(verdict+session.report(arm.removesuffix("_first")))
        if arm == "batch":
            request = channel.recv(64)
            assert sorted(request) == list(range(len(CAPS)))
            verdicts = [session.answer(CAPS[i]) for i in sorted(request)]
            channel.sendall(bytes([sum(verdicts[i] << i for i in request)]))
        else:
            while request := channel.recv(64):
                assert len(request) == 1 and request[0] < len(CAPS)
                channel.sendall(bytes([session.answer(CAPS[request[0]])]))
        return session.solved


class Client:
    def __init__(self, channel):
        self.channel = channel
        self.bytes_in = 0
        self.bytes_out = 0
        self.rpcs = 0

    def read(self):
        packet = self.channel.recv(64)
        assert packet, "worker closed before delivering a reply"
        self.bytes_in += len(packet)
        return packet

    def ask(self, payload):
        self.channel.sendall(payload)
        self.bytes_out += len(payload)
        self.rpcs += 1
        return self.read()

    def verify_caps(self, arm):
        if arm == "batch":
            reply = self.ask(bytes(ORDER))
            assert len(reply) == 1 and reply[0] < (1 << len(CAPS))
            return [(reply[0] >> i) & 1 for i in range(len(CAPS))]
        observed = {}
        remaining = ORDER
        endpoints = None
        if arm in ("fixed", "tagged"):
            endpoints = decode(self.read(), arm)
        if arm.endswith("_first"):
            i, *remaining = ORDER
            reply = self.ask(bytes([i]))
            assert reply[0] in (0, 1)
            observed[i] = reply[0]
            endpoints = decode(reply[1:], arm.removesuffix("_first"))
        for i in remaining:
            prior = {p for j, p in observed.items() if (p and j <= i) or (not p and j >= i)}
            assert len(prior) <= 1
            if prior:
                observed[i] = prior.pop()
                continue
            status = screen(*endpoints, CAPS[i]) if endpoints else "unknown"
            if status == "unknown":
                reply = self.ask(bytes([i]))
                assert reply in (b"\x00", b"\x01")
                observed[i] = reply[0]
            else:
                observed[i] = int(status == "pass")
        return [observed[i] for i in range(len(CAPS))]


def service_case(engine, material, beta, arm):
    start = perf_counter_ns()
    client_sock, worker_sock = socketpair(AF_UNIX, SOCK_SEQPACKET)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker, worker_sock, engine, material, beta, arm)
        try:
            with client_sock:
                client = Client(client_sock)
                outcomes = client.verify_caps(arm)
                client_sock.shutdown(SHUT_WR)
            details = future.result()
        except BaseException:
            future.result()
            raise
    elapsed = perf_counter_ns()-start
    measurements = dict(verdicts="".join(map(str, outcomes)), nominal_solves=1, exact_solves=len(details),
                        masks=" ".join(map(str, details)),
                        payload_up=client.bytes_out, payload_down=client.bytes_in,
                        exchanges=client.rpcs+int(arm in ("fixed", "tagged")), wall_ns=elapsed)
    return measurements, details


def compatible(pressure, truth):
    return (max(truth) <= pressure)


def run(timing, arms):
    start = process_time()
    catalogue = {(r["sha256"], r["schedule"]): (r["head"], r["flow"]) for r in read(TRUTH.name)}
    engine = Plenum()
    rows = []
    repeats = 3 if timing else 1
    for window, (source, digest, material, _) in enumerate(asset_records()):
        for schedule in (0, 1):
            head, flow = catalogue[digest, schedule]
            beta = np.where((np.arange(M)+schedule)%2 == 0, float(STRENGTHS[1]), float(STRENGTHS[0]))
            target = "".join(str(int(compatible(cap, head))) for cap in CAPS)
            assert target == "".join(str(int(compatible(cap, flow))) for cap in CAPS)
            for repeat in range(repeats):
                rotation = (window+schedule+repeat) % len(arms)
                for arm in arms[rotation:]+arms[:rotation]:
                    values, details = service_case(engine, material, beta, arm)
                    assert values["verdicts"] == target
                    for j, calculated in details.items():
                        assert abs(calculated-head[j]) < GUARD and abs(calculated-flow[j]) < GUARD
                    rows.append(dict(source=source, sha256=digest, schedule=schedule, arm=arm,
                                     repeat=repeat, **values))
        assert process_time()-start < 280
    assert len(rows) == 190*len(arms)*repeats
    assert sum(r["nominal_solves"]+r["exact_solves"] for r in rows) <= 35000
    fields = ("verdicts", "exact_solves", "masks", "exchanges")
    by_case = {(r["sha256"], r["schedule"], r["arm"], r["repeat"]): r for r in rows}
    for r in rows:
        key = (r["sha256"], r["schedule"])
        if r["arm"].startswith("tagged"):
            fixed = by_case[(*key, r["arm"].replace("tagged", "fixed"), r["repeat"])]
            assert all(r[name] == fixed[name] for name in fields)
    return rows, process_time()-start


def evaluate(rows, arms):
    samples = {}
    for row in rows:
        key = (row["sha256"], row["schedule"], row["arm"])
        samples.setdefault(key, []).append(row)
    panel = []
    for key in samples:
        group = samples[key]
        record = group[0]
        for row in group:
            assert all(v == row[k] for k, v in record.items() if k not in ("repeat", "wall_ns"))
        panel.append({**record, "wall_ns": median(r["wall_ns"] for r in group)})
    for source in ["all", *dict.fromkeys(r["source"] for r in panel)]:
        for arm in arms:
            data = [r for r in panel if r["arm"] == arm and (source == "all" or r["source"] == source)]
            counters = [sum(r[k] for r in data)
                        for k in ("exact_solves", "payload_up", "payload_down", "exchanges")]
            print(source, arm, len(data), *counters, f"{sum(r['wall_ns'] for r in data)/1e6:.3f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="rerun one live pass over every arm, verifying all deterministic results")
    parser.add_argument("--first", action="store_true", help="include the summary in the first verdict reply")
    args = parser.parse_args()
    output, arms = (FIRST, FIRST_ARMS) if args.first else (OUT, ARMS)
    rows, cpu = run(timing=not args.verify, arms=arms)
    if args.verify:
        with output.open() as f:
            stored = {(r["sha256"], r["schedule"], r["arm"]): r
                      for r in csv.DictReader(f) if r["repeat"] == "0"}
        assert len(stored) == len(rows)
        for row in rows:
            reference = stored[row["sha256"], str(row["schedule"]), row["arm"]]
            assert all(str(v) == reference[k] for k, v in row.items() if k != "wall_ns")
    else:
        output.write_text(table(rows))
        evaluate(rows, arms)
    print(f"{len(rows)} live local sessions, {cpu:.2f} CPU seconds")


if __name__ == "__main__":
    main()
