"""Inspect a publishable source tree. Never print credential values."""
from __future__ import annotations
import argparse, ast, json, re
from pathlib import Path

PATTERNS={
    'provider_key':re.compile(rb'(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{24,}'),
    'github_token':re.compile(rb'(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,})'),
    'aws_access_key':re.compile(rb'AKIA[0-9A-Z]{16}'),
    'private_key':re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'credential_url':re.compile(rb'https?://[^\s/:]+:[^\s/@]+@'),
    'bearer_literal':re.compile(rb'Bearer [A-Za-z0-9_=-]{24,}'),
    'personal_path':re.compile(rb'/(?:new_disk[0-9]+|Users/[^/\s]+|home/[^/\s]+)/'),
}
FORBIDDEN={'.git','.venv','__pycache__','.pytest_cache','node_modules','private','runs'}

def known_secrets(paths):
    values=set()
    for p in paths:
        for line in p.read_text().splitlines():
            m=re.match(r'\s*(?:export\s+)?([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)[A-Z0-9_]*)\s*=\s*(.*)',line)
            if m:
                value=m.group(2).strip().strip('"\'')
                if len(value)>=8:values.add(value.encode())
            m=re.match(r'\s*password\s*[:=]\s*(\S+)',line,re.I)
            if m and len(m.group(1))>=8:values.add(m.group(1).encode())
    return values

def inspect(root, secrets=()):
    issues=[];count=0
    for p in sorted(root.rglob('*')):
        rel=p.relative_to(root).as_posix()
        if p.is_symlink():issues.append({'path':rel,'category':'symlink'});continue
        if p.is_dir():
            if p.name in FORBIDDEN:issues.append({'path':rel,'category':'excluded_directory'})
            continue
        count+=1
        if ((p.name.startswith('.env') or p.suffix=='.env') and p.name!='.env.example') or p.name.startswith('._') or p.suffix in {'.pem','.key','.log','.db','.sqlite','.sqlite3','.pyc','.zip','.tar','.gz'} or p.name in {'.DS_Store','id_rsa','id_ed25519','known_hosts','authorized_keys'}:
            issues.append({'path':rel,'category':'excluded_file'})
        data=p.read_bytes()
        for label,pattern in PATTERNS.items():
            for m in pattern.finditer(data):issues.append({'path':rel,'line':data[:m.start()].count(b'\n')+1,'category':label})
        for value in secrets:
            if value in data:issues.append({'path':rel,'category':'known_credential'})
        if p.suffix=='.py':
            try:ast.parse(data.decode())
            except (SyntaxError,UnicodeError):issues.append({'path':rel,'category':'invalid_python'})
        if p.suffix=='.md':
            for target in re.findall(r'\]\(([^)]+)\)',data.decode()):
                if ':' in target or target.startswith('#'):continue
                target=target.split('#')[0]
                if target and not (p.parent/target).exists():issues.append({'path':rel,'category':'broken_local_link','target':target})
    return {'files_checked':count,'findings':issues,'status':'passed' if not issues else 'failed'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    p.add_argument('--secret-file',type=Path,action='append',default=[],help='Private file used only for exact comparisons; values are never printed')
    a=p.parse_args();result=inspect(a.directory.resolve(),known_secrets(a.secret_file));print(json.dumps(result,indent=2));raise SystemExit(bool(result['findings']))

if __name__=='__main__':main()
