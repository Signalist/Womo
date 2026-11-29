"""Pin code, readouts and task distributions before opening independent goal splits."""
import hashlib,json,datetime
from pathlib import Path
from common import root,p1,p2,save
for folder in (p1,p2):
    files=[*folder.glob('*.py'),*folder.glob('config.json'),folder/'weights.npz',folder/'calibration.json',root/'common.py',root/'run.py']
    manifest=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    assert not (folder/'frozen.json').exists();save(folder/'frozen.json',manifest)
