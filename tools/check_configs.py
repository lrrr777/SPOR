#!/usr/bin/env python3
"""Parse all saved configs without importing CUDA models or launching training."""
import ast
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile

import configargparse
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from train import render, VENDOR


def parser_namespace(method):
    vendor = ROOT/'vendor'/VENDOR[method]
    space = {'configargparse': configargparse, 'ast': ast}
    selected = []
    for filename, names in [('utils.py', ['parse_list', 'str2bool', 'load_args']),
                            ('train_ours.py', ['load_args_ours'] if method == 'nerf' else [])]:
        text = (vendor/filename).read_text()
        for n in ast.parse(text).body:
            if isinstance(n, ast.FunctionDef) and n.name in names:
                selected.append(n)
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), '<isolated config parsers>', 'exec'), space)
    return space


def main():
    records = []
    with tempfile.TemporaryDirectory(prefix='spor-config-check-') as td:
        temp = Path(td)
        for method in VENDOR:
            space = None if method == 'angelo' else parser_namespace(method)
            for scene in range(1, 55):
                name = f'scene_{scene:03d}'
                text, suffix = render(method, name, temp/'data', temp/'runtime', temp/'output')
                p = temp/(method+name+suffix)
                p.write_text(text)
                if method == 'angelo':
                    config = yaml.safe_load(text)
                    views = config['dataset']['num_views']
                    assert config['dataset']['root_dir'].startswith(str(temp))
                else:
                    previous = sys.argv
                    try:
                        sys.argv = ['parser-test', '--my-config', str(p)]
                        with contextlib.redirect_stderr(io.StringIO()) as errors:
                            try:
                                args = space['load_args_ours' if method == 'nerf' else 'load_args']()
                            except SystemExit as e:
                                raise AssertionError(f'{method} {name}: {errors.getvalue()}') from e
                    finally:
                        sys.argv = previous
                    views = args.num_views if method == 'nerf' else None
                    if method == 'nerf':
                        assert args.init_radiance_field is None, (name, 'The string None is not a null warm start')
                        assert args.resume is None
                    assert isinstance(args.aabb, list) and len(args.aabb) == 6
                    assert args.device == 'cuda:0'
                records.append({'method': method, 'scene': name, 'parser': 'PASS', 'num_views_argument': views})
    return {'status': 'PASS', 'configs_parsed': len(records), 'GPU_used': False, 'training_started': False, 'checks': records}


if __name__ == '__main__':
    result = main()
    if len(sys.argv) == 3 and sys.argv[1] == '--output':
        Path(sys.argv[2]).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'checks'}, indent=2))
