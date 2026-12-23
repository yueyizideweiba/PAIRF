from pathlib import Path
import hashlib
here=Path(__file__).resolve().parent
root=Path.cwd()
d=root/'revision/决策解析版'
files=[d/'crash/deepaccident'/f for f in ['map37.pt','road_fit.py','road_data.py']]
files+=[d/'audit/method/inputs'/f for f in ['main.csv.gz','extra.csv.gz']]
files+=[root/'revision/triad/maneuver.py',root/'experiments/solver/path_contact.py',root/'experiments/solver/paired_braking.py']
p=here.parent/'predict'
src=[p/f for f in ['axis37.pt','axis41.pt','axis53.pt','history37.pt','current_axis37.pt','single37.pt','base.py','road_data.py','train.py','prepare.py']]
signature=lambda a:hashlib.sha256(a.read_bytes()).hexdigest()
(here/'source.sha256').write_text(''.join(f'{signature(f)}  {f.relative_to(root)}\n' for f in files))
(here/'predict.sha256').write_text(''.join(f'{signature(f)}  ../predict/{f.name}\n' for f in src))
