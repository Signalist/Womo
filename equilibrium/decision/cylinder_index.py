"""Count released trajectories using each Arrow stream's small first header."""
import json
import mmap
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pyarrow as pa
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fieldstudy' / 'fluid'))
from fetch_control import BASE, REV, fetch


def trajectory(entry):
    size = entry['size']
    mem = mmap.mmap(-1, size)
    head = fetch(BASE + entry['path'], 8192, (0, size))
    mem[:len(head)] = head
    reader = pa.BufferReader(pa.py_buffer(mem))
    schema = pa.ipc.read_schema(reader)
    batch = pa.ipc.read_record_batch(pa.ipc.read_message(reader), schema)
    names = batch.column('sim_id').to_pylist()
    # Every shard in this release has exactly one batch, followed by the IPC terminator.
    assert size - reader.tell() == 8 and all(name.endswith('.h5') for name in names)
    return {'path': entry['path'], 'sha256': entry['lfs']['oid'], 'ids': names}


if __name__ == '__main__':
    url = f'https://huggingface.co/api/datasets/AI4Science-WestlakeU/RealPDEBench/tree/{REV}/controlled_cylinder/hf_dataset/real'
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(trajectory, [e for e in response.json() if e['path'].endswith('.arrow')]))
    grouped = {}
    for row in rows:
        for name in row['ids']:
            re, freq = name.removesuffix('.h5').split('_')
            grouped.setdefault((int(re),float(freq)), []).append(name)
    out = dict(revision=REV, trajectories=sum(len(r['ids']) for r in rows),
               distinct_conditions=len(grouped), repeated_settings=[v for v in grouped.values() if len(v)>1],
               rows=rows)
    (HERE/'cylinder_index.json').write_text(json.dumps(out, indent=2)+'\n')
    print(out['trajectories'], out['distinct_conditions'], out['repeated_settings'])
