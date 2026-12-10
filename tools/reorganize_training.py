"""Move known historical training entry points to model_training/legacy.
Dry run by default. Run only after all training/chat processes have exited.
"""
import argparse
import ast
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OLD={'prepare_chat_data','train_chat_numpy','prepare_tinystories','train_tinystories',
     'train_tinystories_numpy','train_dialogue_numpy','diagnose_dialogue','diagnose_dialogue_batch'}


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT).decode('utf-8')


def imported(tree):
    names=set()
    for n in ast.walk(tree):
        if isinstance(n,ast.Import):
            for a in n.names: names.update(a.name.split('.'))
        elif isinstance(n,ast.ImportFrom):
            if n.module: names.update(n.module.split('.'))
            names.update(a.name for a in n.names)
    return names


def relocated(src):
    # Known old scripts calculate repository root from their location. Update
    # that exact expression; unknown __file__ uses are deliberately rejected.
    text=src.replace('Path(__file__).resolve().parents[1]', 'Path(__file__).resolve().parents[2]')
    remainder=text.replace('Path(__file__).resolve().parents[2]','')
    if '__file__' in remainder: raise ValueError('Unrecognized path expression')
    tree=ast.parse(text); lines=text.splitlines(keepends=True); at=0
    for n in tree.body:
        if (at==0 and isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str)) or (isinstance(n,ast.ImportFrom) and n.module=='__future__'):
            at=n.end_lineno
        else: break
    # Preserve encoding declarations/shebangs even without docstring.
    while at<len(lines) and (lines[at].startswith('#!') or (at<2 and re.search(r'coding[:=]',lines[at]))): at+=1
    bootstrap='\n# Legacy entry point: shared engine modules remain in model_training/.\nimport sys as _legacy_sys\nfrom pathlib import Path as _LegacyPath\n_legacy_sys.path.insert(1, str(_LegacyPath(__file__).resolve().parents[1]))\n\n'
    result=''.join(lines[:at])+bootstrap+''.join(lines[at:]); compile(result,'<relocated>','exec')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--apply',action='store_true'); args=p.parse_args()
    files=[ROOT/x for x in git('ls-files','-z','--','*.py').split('\0') if x]
    sources={}; imports={}
    for path in files:
        # Tracked files outside the directory can import these entry points too.
        if not path.is_file(): raise RuntimeError('Tracked Python file missing: '+str(path))
        text=path.read_text(encoding='utf-8-sig')
        sources[path]=text; imports[path]=imported(ast.parse(text,filename=str(path)))
    candidates={p for p in files if p.parent==ROOT/'model_training' and p.stem in OLD}
    planned={}; kept={}
    for path in sorted(candidates):
        dest=path.parent/'legacy'/path.name
        if dest.exists(): kept[path]='Destination already exists'; continue
        if git('status','--porcelain','--',str(path.relative_to(ROOT))).strip(): kept[path]='Commit local changes first'; continue
        try: planned[path]=relocated(sources[path])
        except ValueError as exc: kept[path]=str(exc)
    # Fixed point: leave a module in place if any non-moving tracked Python
    # file imports it. No broken static import edges from active modules.
    changed=True
    while changed:
        changed=False
        for path in list(planned):
            dependents=[str(q.relative_to(ROOT)) for q,names in imports.items() if q!=path and q not in planned and path.stem in names]
            if dependents:
                kept[path]='Imported by '+', '.join(dependents); del planned[path]; changed=True
    for path,reason in sorted(kept.items()): print('KEEP',path.relative_to(ROOT),':',reason)
    for path in sorted(planned): print('MOVE',path.relative_to(ROOT),'->',path.parent.relative_to(ROOT)/'legacy'/path.name)
    print('Planned moves:',len(planned))
    print('Shared V3 dependencies (including prepare_dialogue_data.py) stay in place.')
    print('Static Python imports checked; dynamic imports and old README commands are not guaranteed.')
    if not args.apply: print('Dry run only. After checking output, run with --apply.'); return
    if not planned: return
    (ROOT/'model_training/legacy').mkdir(exist_ok=True)
    for path,text in sorted(planned.items()):
        dest=path.parent/'legacy'/path.name
        subprocess.run(['git','mv','--',str(path.relative_to(ROOT)),str(dest.relative_to(ROOT))],cwd=ROOT,check=True)
        dest.write_text(text,encoding='utf-8',newline='\n')
        subprocess.run(['git','add','--',str(dest.relative_to(ROOT))],cwd=ROOT,check=True)
    print('Done. Review git diff --cached and run --help checks before committing.')

if __name__=='__main__': main()
