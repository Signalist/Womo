"""Replay a published entry point in a fresh working directory, preserving the archived observations."""
import argparse,shutil,subprocess,sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('study',choices=['correction','response','intervention'])
args=ap.parse_args()
dirs={'correction':'path_01_budgeted_planning','response':'path_02_decision_relevant_response','intervention':'path_03_identifiability_intervention'}
folder=dirs[args.study];base=Path(tempfile.mkdtemp(prefix='.reproduction-',dir=root))
(base/'research_v2').symlink_to(root.parent/'research_v2',target_is_directory=True)
project=base/'research_v3';local=project/folder;local.mkdir(parents=True)
for f in root.glob('*.py'):shutil.copyfile(f,project/f.name)
for pattern in ('*.py','config.json','calibration.json','weights.npz'):
    for f in (root/folder).glob(pattern):shutil.copyfile(f,local/f.name)
print('Output:',local,flush=True)
cmd={'correction':['correction.py'],'response':['study.py','work','--count','2'],'intervention':['experiment.py','test']}[args.study]
subprocess.run([sys.executable,'run.py',folder,'reproduction',*cmd],cwd=project,check=True)
