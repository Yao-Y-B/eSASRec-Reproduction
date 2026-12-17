"""Fetch only the authors' published archives and check each SHA-256 before use."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.parse
import urllib.request
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = 'https://disk.yandex.ru/d/v7yUTbJXYvd0kA'
ARCHIVES = {
    's3_beauty': '429caa2f1853e0491691942e4b324f00c07a76eea54c508ee06d04a2d3ccafd5',
    's3_toys': 'b329bdc41ee3610af01c75c0a10ce25063a1392bd8c1e1c6b16a9df1f4482394',
    's3_sports': '26725ae7270fe26958b4cc468c80732beb27e58842635c852706ad1f5656ca7e',
    'ml_1m': '9adb19f9939e67b2293774ad30fa590ed548f8c87dce558f9ce43fed2c187b08',
    'kion_r': 'eb870bed2d9e48450eefbd5cc1ebca82e4b1435c9e0ca2f8a69d9c806b0d84f6',
    'ml_20m': 'ee5c965e4df0d5d9a085b510cecbd502f0790d1e205247d49ca109114836eb69',
}

def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def fetch(name):
    file = ROOT / 'data_audit' / (name + '.zip')
    sha = ARCHIVES[name]
    if not file.exists():
        url = 'https://cloud-api.yandex.net/v1/disk/public/resources?' + urllib.parse.urlencode(
            {'public_key': PUBLIC, 'limit': 100})
        with urllib.request.urlopen(url, timeout=45) as response:
            index = json.load(response)['_embedded']['items']
        metadata = next(it for it in index if it['name'] == file.name)
        assert metadata['sha256'] == sha
        part = file.with_suffix('.part')
        with urllib.request.urlopen(metadata['file'], timeout=110) as src, part.open('wb') as out:
            shutil.copyfileobj(src, out)
        assert digest(part) == sha
        part.replace(file)
    assert digest(file) == sha
    with ZipFile(file) as archive:
        print('Verified', name, archive.namelist()[:12], flush=True)
    return file

def prepare(name):
    file = fetch(name)
    data = ROOT / 'upstream' / 'data' / name
    with (data/'statistics.csv').open(encoding='utf-8-sig') as stream:
        stats = next(csv.DictReader(stream))
    schemes = ['time_split'] if name == 'kion_r' else ['leave_one_out']
    if name == 'ml_20m':
        schemes.append('time_split')
    with ZipFile(file) as archive:
        for scheme in schemes:
            folder = data / scheme
            folder.mkdir(exist_ok=True)
            report = dict(dataset=name, source=PUBLIC, archive_sha256=ARCHIVES[name], scheme=scheme,
                          users=int(stats['n_users']), items=int(stats['n_items']))
            for split in ['train','holdout']:
                target = folder / (split + '.csv')
                archive_name = f'{name}/{scheme}/{target.name}'
                with archive.open(archive_name) as contents:
                    expected = hashlib.file_digest(contents,'sha256').hexdigest()
                if not target.exists():
                    temp = target.with_suffix('.part')
                    with archive.open(archive_name) as src, temp.open('wb') as out:
                        shutil.copyfileobj(src, out)
                    assert digest(temp) == expected
                    temp.replace(target)
                assert digest(target) == expected
                with target.open('rb') as contents:
                    n = sum(1 for line in contents) - 1
                assert n == int(stats[f'{scheme}_n_{split}_interactions']), (name,scheme,split,n)
                report[split] = dict(sha256=expected, rows=n)
            if scheme == 'leave_one_out':
                report['correction'] = float(stats['loo_correction_leave_one_out'])
                assert abs(report['holdout']['rows']/report['users']-report['correction']) < 1e-12
            output = ROOT / 'data_audit' / f'{name}_{scheme}.json'
            output.write_text(json.dumps(report,indent=2),encoding='utf8')
            print(output.name, report['train']['rows'], report['holdout']['rows'],flush=True)

if __name__ == '__main__':
    for dataset in sys.argv[1:]:
        prepare(dataset)
