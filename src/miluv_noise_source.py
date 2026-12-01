"""Fetch bounded archive prefixes and decode native stationary gyroscope records."""

import argparse
import bz2
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import time
import zlib

import numpy as np
import requests

from cook_source import byte_range


DATA = Path("data/packet_value/miluv_noise")
SPECS = Path("configs/icml/miluv_noise_members.json")
TOPICS = {"/camera/imu": "camera", "/mavros/imu/data_raw": "autopilot"}
UINT32 = struct.Struct("<I")
SECOND_NS = 10**9


def checked_range(source, low, high):
    for attempt in range(4):
        try:
            value, total = byte_range(source["upstream"], low, high)
            if total != source["full_zip_size"]:
                raise ValueError("Publisher archive size changed")
            return value
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def fetch_member(source, member, repeat, destination=DATA):
    device = member["name"].split("/")[1]
    path = destination / f"{device}.deflate"
    offset = member["header_offset"]
    expected = source["prefix_bytes"]
    if path.is_file() and path.stat().st_size == expected and not repeat:
        return device
    header = checked_range(source, offset, offset + 29)
    if header[:4] != b"PK\x03\x04" or int.from_bytes(header[8:10], "little") != 8:
        raise ValueError(f"Entry is not deflated at {offset}")
    name_length, extra_length = struct.unpack_from("<HH", header, 26)
    name = checked_range(source, offset + 30, offset + 29 + name_length).decode("utf-8")
    if name != member["name"]:
        raise ValueError(f"Member name mismatch: {name}")
    start = offset + 30 + name_length + extra_length
    step = (5 if repeat else 8) * 2**20
    temporary = path.with_suffix(".repeat" if repeat else ".part")
    with temporary.open("wb") as out:
        for low in range(start, start + expected, step):
            data = checked_range(source, low, min(low + step, start + expected) - 1)
            out.write(data)
    if repeat:
        if file_hash(temporary) != file_hash(path):
            raise ValueError(f"Independently requested prefixes differed: {device}")
        temporary.unlink()
    else:
        temporary.replace(path)
    return device


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(repeat=False):
    source = json.loads(SPECS.read_text())
    DATA.mkdir(parents=True, exist_ok=True)
    end = source["full_zip_size"]
    tail = checked_range(source, end - 65536, end - 1)
    if hashlib.sha256(tail).hexdigest() != source["index_tail_sha256"]:
        raise ValueError("Archive directory digest changed")
    with ThreadPoolExecutor(max_workers=3) as pool:
        for device in pool.map(lambda member: fetch_member(source, member, repeat), source["members"]):
            print("Verified publisher byte range for", device, flush=True)


def field_map(payload):
    fields = {}
    start = 0
    while start < len(payload):
        size, = UINT32.unpack_from(payload, start)
        start += 4
        field, value = payload[start:start + size].split(b"=", 1)
        fields[field] = value
        start += size
    return fields


def bag_records(stream):
    while (header_len := stream.read(4)):
        if len(header_len) < 4:
            break
        payload = stream.read(UINT32.unpack(header_len)[0])
        if len(payload) < UINT32.unpack(header_len)[0]:
            break
        length_prefix = stream.read(4)
        if len(length_prefix) < 4:
            break
        length = UINT32.unpack(length_prefix)[0]
        content = stream.read(length)
        if len(content) < length:
            break
        yield field_map(payload), content


def decode_imu(data):
    _, secs, nsecs, frame_size = struct.unpack_from("<IIII", data)
    if nsecs >= SECOND_NS or len(data) != 312 + frame_size:
        raise ValueError("Unexpected sensor_msgs/Imu layout")
    gyro_offset = 16 + frame_size + (4 + 9) * 8
    return secs * SECOND_NS + nsecs, struct.unpack_from("<ddd", data, gyro_offset)


def raw_records(path):
    with path.open("rb") as bag:
        if bag.readline() != b"#ROSBAG V2.0\n":
            raise ValueError("Unexpected bag magic")
        for header, data in bag_records(bag):
            if header[b"op"] == b"\x05":
                compression = header[b"compression"]
                if compression == b"bz2":
                    data = bz2.decompress(data)
                elif compression != b"none":
                    raise ValueError(f"Unimplemented chunk compression: {compression!r}")
                if len(data) != UINT32.unpack(header[b"size"])[0]:
                    raise ValueError("ROS bag chunk has unexpected length")
                yield from bag_records(io.BytesIO(data))


def parse_prefix(device, data_path=DATA, end_second=1381):
    prefix = data_path / f"{device}.deflate"
    plain = data_path / f"{device}.bag.part"
    decomp = zlib.decompressobj(-15)
    with prefix.open("rb") as src, plain.open("wb") as out:
        prefix_sha = hashlib.file_digest(src, "sha256").hexdigest()
        src.seek(0)
        for part in iter(lambda: src.read(2**20), b""):
            out.write(decomp.decompress(part))

    connections = {}
    gyros = defaultdict(list)
    metadata = {}
    samples = {}
    expected_topics = {name.encode(): kind for name, kind in TOPICS.items()}
    for header, data in raw_records(plain):
        op = header[b"op"]
        if op == b"\x07":
            possible_topic = header[b"topic"]
            if possible_topic in expected_topics:
                spec = field_map(data)
                if spec[b"type"] != b"sensor_msgs/Imu":
                    raise ValueError(f"Unexpected ROS message type in {possible_topic!r}")
                conn = header[b"conn"]
                connections[conn] = expected_topics[possible_topic]
                metadata[connections[conn]] = possible_topic.decode()
        elif op == b"\x02" and header[b"conn"] in connections:
            kind = connections[header[b"conn"]]
            decoded = decode_imu(data)
            values = gyros[kind]
            if len(values) < 2 or len(values) in (2048, 32768):
                samples[f"{kind}_{len(values)}"] = np.frombuffer(data, dtype=np.uint8)
            if not values or decoded[0] - values[0][0] < (end_second + 9) * SECOND_NS:
                values.append(decoded)
            if len(gyros) == len(TOPICS) and all(g[-1][0] - g[0][0] >= end_second * SECOND_NS for g in gyros.values()):
                break
    if set(gyros) != set(TOPICS.values()):
        raise ValueError(f"Missing gyroscope topics for {device}: {metadata}")
    for kind, values in gyros.items():
        times, vectors = zip(*values)
        np.savez(data_path / f"{device}-{kind}.npz", ts=np.asarray(times, dtype=np.int64), xyz=np.asarray(vectors))
        print(device, kind, len(times), (times[-1] - times[0]) / SECOND_NS, metadata[kind], flush=True)
    np.savez(data_path / f"{device}-raw-samples.npz", **samples)
    plain.unlink()
    return {"device": device, "sha256": prefix_sha, "bytes": prefix.stat().st_size, "topics": metadata}


def parse():
    members = json.loads(SPECS.read_text())["members"]
    logs = [parse_prefix(m["name"].split("/")[1]) for m in members]
    (DATA / "sources.json").write_text(json.dumps(logs, indent=2) + "\n")

def verify_messages():
    from rosbags.typesys import Stores, get_typestore

    codec = get_typestore(Stores.ROS1_NOETIC)
    checked = 0
    for record in json.loads((DATA / "sources.json").read_text()):
        device = record["device"]
        with np.load(DATA / f"{device}-raw-samples.npz") as samples:
            for kind in record["topics"]:
                with np.load(DATA / f"{device}-{kind}.npz") as series:
                    for name in (key for key in samples if key.startswith(kind + "_")):
                        msg = codec.deserialize_ros1(samples[name].tobytes(), "sensor_msgs/msg/Imu")
                        index = int(name.split("_")[-1])
                        stamp = msg.header.stamp.sec * SECOND_NS + msg.header.stamp.nanosec
                        vec = msg.angular_velocity
                        np.testing.assert_array_equal([vec.x, vec.y, vec.z], series["xyz"][index])
                        assert stamp == series["ts"][index]
                        checked += 1
    details = {"decoded_samples_identical": checked, "independent_decoder": "rosbags 0.11.2"}
    Path("results/icml/miluv_directional_noise_decoder.json").write_text(json.dumps(details, indent=2) + "\n")
    print(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fetch", "fetch-again", "parse", "verify-messages"))
    args = parser.parse_args()
    if args.phase == "parse":
        parse()
    elif args.phase == "verify-messages":
        verify_messages()
    else:
        fetch(repeat=args.phase == "fetch-again")


if __name__ == "__main__":
    main()
