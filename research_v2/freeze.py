"""Seal the experiment sources and decision rule before running the independent seeds."""
import datetime
import hashlib
import json
import sys
from pathlib import Path
d=Path(sys.argv[1])
files=[Path('physics.py'),Path('run.py'),*sorted(d.glob('*.py')),*sorted(d.glob('*config.json'))]
if (d/'frozen.json').exists():
    raise SystemExit('A freeze already exists')
(d/'frozen.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},development=sys.argv[2]),indent=2)+'\n')
