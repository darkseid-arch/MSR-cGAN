"""Static checks only; project modules and model code are never imported."""
import ast
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote


def check(root):
    root = Path(root).resolve()
    errors, trees = [], {}
    local = {p.stem for p in root.glob('*.py')} | {'msrcgan'}
    external = {'torch','numpy','PIL','tifffile'}
    for source in root.rglob('*.py'):
        relative = source.relative_to(root).as_posix()
        try:
            tree = ast.parse(source.read_text(encoding='utf-8-sig'),filename=relative)
            trees[relative] = tree
        except SyntaxError as exc:
            errors.append(f'Syntax: {relative}: {exc}')
            continue
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.level:
                base = source.parent
                for _ in range(node.level-1):
                    base = base.parent
                path = base.joinpath(*(node.module or '').split('.'))
                if node.module and not path.with_suffix('.py').is_file() and not (path/'__init__.py').is_file():
                    errors.append(f'Missing relative import: {relative}: {node.module}')
            elif isinstance(node,(ast.Import,ast.ImportFrom)):
                names = [n.name for n in node.names] if isinstance(node,ast.Import) else [node.module or '']
                for name in names:
                    top = name.split('.')[0]
                    if top in local:
                        path = root.joinpath(*name.split('.'))
                        if not path.with_suffix('.py').is_file() and not (path/'__init__.py').is_file():
                            errors.append(f'Missing local import: {relative}: {name}')
                    elif top and top not in sys.stdlib_module_names|external:
                        errors.append(f'Undeclared dependency: {relative}: {name}')
    config_fields = {}
    for node in ast.walk(trees['msrcgan/model.py']):
        if isinstance(node,ast.ClassDef) and node.name in ('GeneratorConfig','DiscriminatorConfig'):
            config_fields[node.name] = {n.target.id for n in node.body if isinstance(n,ast.AnnAssign)}
    configs = sorted((root/'configs').glob('*.json'))+[root/'gpu_config.json']
    for path in configs:
        cfg = json.loads(path.read_text(encoding='utf-8'))
        for key,cls in (('generator','GeneratorConfig'),('discriminator','DiscriminatorConfig')):
            if set(cfg[key])-config_fields[cls]:
                errors.append(f'Unknown model fields: {path.name}: {key}')
        t,d,v = cfg['training'],cfg['data'],cfg['validation']
        if t['update_order'] not in ('epoch','batch') or t['precision'] not in ('fp32','fp16','bf16'):
            errors.append(f'Invalid training settings: {path.name}')
        if t['schedule'] not in ('step','constant_then_exponential') or min(t['epochs'],t['batch_size'])<1:
            errors.append(f'Invalid schedule: {path.name}')
        fg,bg,ignored = (set(d.get(k,[])) for k in ('foreground_values','background_values','ignore_values'))
        if not fg or not bg or fg&bg or fg&ignored or bg&ignored:
            errors.append(f'Invalid raw-mask value sets: {path.name}')
        if min(d['crop_size'],v['size'])<32 or not 0<=v['overlap']<v['size']:
            errors.append(f'Invalid crop/tile settings: {path.name}')
        if len(d['channels'])!=cfg['generator'].get('in_channels',3) or len(d['channels'])!=cfg['discriminator'].get('in_channels',3):
            errors.append(f'Band mismatch: {path.name}')
    profile = json.loads((root/'gpu_profile.json').read_text(encoding='utf-8'))
    options = set()
    for node in ast.walk(trees['run.py']):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument':
            options.update(a.value for a in node.args if isinstance(a,ast.Constant) and isinstance(a.value,str))
    for command,args in profile['commands'].items():
        if not (root/args[0]).is_file():
            errors.append(f'Missing GPU command script: {command}')
        for arg in args:
            if arg.startswith('--') and arg not in options:
                errors.append(f'Unknown GPU command option: {arg}')
            if '{root}/' in arg and not (root/arg.split('{root}/',1)[1]).is_file():
                errors.append(f'Missing GPU command config: {arg}')
    for path in root.rglob('*'):
        if path.is_file() and path.suffix in ('.py','.md','.txt','.json','.html'):
            text = path.read_text(encoding='utf-8-sig')
            if '\ufffd' in text or any('\u4e00'<=c<='\u9fff' for c in text):
                errors.append(f'Unexpected replacement/CJK text: {path.relative_to(root)}')
            if path.suffix=='.md':
                if text.count('```')%2:
                    errors.append(f'Unbalanced Markdown fences: {path.name}')
                for target in re.findall(r'\]\(([^)]+)\)',text):
                    if target.startswith(('https:','http:','#','mailto:')):
                        continue
                    location = unquote(target.split('#',1)[0].strip('<>'))
                    if location and not (path.parent/location).is_file():
                        errors.append(f'Missing doc link: {path.name}: {target}')
    html = (root/'demo.html').read_text(encoding='utf-8')
    if '<script id="demo-payload" type="application/json">null</script>' not in html:
        errors.append('Missing empty demo payload marker')
    if 'No model prediction or benchmark score is included' not in html:
        errors.append('Missing initial demo status statement')
    return {'python_files_parsed':len(trees),'configs_checked':len(configs),
            'gpu_commands_checked':len(profile['commands']),'errors':errors,'passed':not errors,
            'project_modules_imported':False,'model_execution':False,'gpu_execution':False}


if __name__=='__main__':
    report = check(Path(__file__).resolve().parents[1])
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report['passed'] else 1)
