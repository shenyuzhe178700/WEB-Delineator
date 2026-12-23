"""Shared run records; stdlib only. Scientific algorithms remain external."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, path)

def now():
    return datetime.now(timezone.utc).isoformat()

def resolve(value, config_path):
    if not value:
        raise ValueError('尚未配置路径')
    path = Path(value)
    return path.resolve() if path.is_absolute() else (Path(config_path).parent / path).resolve()

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def dataset_files(path):
    path = Path(path)
    if path.suffix.lower() == '.shp':
        required = [path.with_suffix(s) for s in ('.shp', '.shx', '.dbf', '.prj')]
        for part in required:
            if not part.is_file() or part.stat().st_size == 0:
                raise FileNotFoundError(f'SHP 配套文件缺失或为空：{part}')
        return required + [path.with_suffix('.cpg')] if path.with_suffix('.cpg').is_file() else required
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return [path]

def hashes(paths):
    return {str(p.resolve()): digest(p) for path in paths for p in dataset_files(path)}

def exact_id(value):
    if isinstance(value, bool) or value is None:
        raise ValueError(f'无效整数编号：{value}')
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        from decimal import Decimal
        number = Decimal(value)
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError(f'编号必须为精确整数：{value}')
        return int(number)
    number = float(value)
    if not math.isfinite(number) or not number.is_integer() or abs(number) > 2**53:
        raise ValueError(f'编号必须为精确整数：{value}')
    return int(number)

def write_csv(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0] if rows else {}))
        writer.writeheader()
        writer.writerows(rows)

def quality(module, native, *, geometry_checked=False, evidence_issues=()):
    """No artificial numeric score; completed never implies independent accuracy."""
    execution, assessment = 'failed', 'not_evaluated'
    if native == 'planned':
        execution = 'planned'
    elif native == 'insufficient_evidence':
        execution, assessment = 'blocked', 'insufficient_evidence'
    elif native in ('REVIEW', 'requires_review'):
        execution, assessment = 'completed_with_review', 'review_required'
    elif native in ('PASS', 'completed', 'success'):
        execution = 'completed'
        assessment = 'internal_checks_passed' if geometry_checked else 'not_evaluated'
    elif native == 'skipped':
        execution = 'skipped'
    issues = list(evidence_issues)
    if issues and execution == 'completed':
        execution, assessment = 'completed_with_review', 'review_required'
    return {'module': module, 'native_status': native, 'execution_status': execution,
            'quality_status': assessment, 'issues': issues,
            'external_accuracy': 'not_evaluated'}

def aggregate(statuses):
    statuses=list(statuses)
    if not statuses:return 'skipped'
    if 'failed' in statuses:return 'failed'
    if all(s=='blocked' for s in statuses):return 'blocked'
    if any(s in ('blocked','completed_with_review') for s in statuses):return 'completed_with_review'
    if all(s=='skipped' for s in statuses):return 'skipped'
    return 'completed'

def exit_code(status):
    return 1 if status=='failed' else 2 if status in ('blocked','completed_with_review','awaiting_selection','awaiting_review') else 0

def verified_paths(paths, root):
    root=Path(root).resolve()
    resolved=[]
    for value in paths:
        path=Path(value)
        if not path.is_absolute():path=root/path
        path=path.resolve()
        if root not in path.parents:raise ValueError(f'成果不属于本次运行目录：{path}')
        dataset_files(path)
        resolved.append(path)
    if not resolved:raise ValueError('缺少必要成果路径')
    return hashes(resolved)

def process_quality(module, code, native, artifact_paths, output):
    expected={'PASS':0,'completed':0,'REVIEW':2,'requires_review':2,
              'insufficient_evidence':2,'FAILED':1,'failed':1}
    if native not in expected or code!=expected[native]:
        raise ValueError(f'子步骤状态/退出码不一致：{native!r}, exit={code}')
    result=quality(module,native,geometry_checked=native in ('PASS','completed'))
    if native in ('PASS','completed'):
        result['output_hashes']=verified_paths(artifact_paths,output)
    return result
