"""Fetch pinned public inputs, verify Hub blob identities and resume completed files."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import time
import requests

ROOT = Path(__file__).resolve().parent / 'inputs'
MODEL = 'ea980cb0a6c2ae4b936e82123acc929f1cec04c1'
DEEPMATH = '5cf055d1fe3d7a2eb19719ac020211469736ae44'
AIME = '83a7f387baaa524a8bda0022eac0541582297103'

def files(kind, repo, rev, dest):
    api = 'https://huggingface.co/api/' + kind + '/' + repo + '/revision/' + rev
    response = requests.get(api, params={'blobs':'true'}, timeout=45)
    response.raise_for_status()
    data = response.json()
    assert data['sha'] == rev
    for blob in data['siblings']:
        name = blob['rfilename']
        if name.endswith(('.parquet', '.safetensors', '.json', 'merges.txt')):
            prefix = 'datasets/' if kind == 'datasets' else ''
            url = f'https://huggingface.co/{prefix}{repo}/resolve/{rev}/{name}'
            yield url, ROOT / dest / Path(name).name, blob

def fetch(job):
    url, target, blob = job
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + '.part')
    expected = blob['lfs']['sha256'] if 'lfs' in blob else blob['blobId']
    def verify(path):
        h = hashlib.sha256() if 'lfs' in blob else hashlib.sha1(f"blob {blob['size']}\0".encode())
        with path.open('rb') as f:
            for block in iter(lambda:f.read(4<<20), b''):
                h.update(block)
        return path.stat().st_size == blob['size'] and h.hexdigest() == expected
    if target.exists() and verify(target):
        return
    if blob['size'] < 16 << 20:
        subprocess.run(['curl','-fLsS','--retry','3','--connect-timeout','20','--max-time','240',
                        '-o',str(part),url],check=True)
    else:
        # Recover interrupted long transfers with bounded, explicitly verified byte ranges.
        cursor = part.stat().st_size if part.exists() else 0
        while cursor < blob['size']:
            end = min(cursor+(16<<20),blob['size'])-1
            for attempt in range(5):
                try:
                    with requests.get(url,params={'range_start':cursor},headers={'Range':f'bytes={cursor}-{end}'},
                                      timeout=(20,60),stream=True) as response:
                        response.raise_for_status()
                        if response.headers.get('Content-Range')!=f"bytes {cursor}-{end}/{blob['size']}":
                            raise ValueError('Download server returned an unexpected range')
                        block=response.content
                        if len(block)!=end-cursor+1:
                            raise IOError('Short HTTP range')
                    break
                except (requests.RequestException,ValueError,IOError):
                    if attempt==4:raise
                    time.sleep(attempt+1)
            with part.open('ab') as stream:stream.write(block)
            cursor=end+1
    if not verify(part):
        raise ValueError(f'Blob mismatch: {part}')
    part.replace(target)
    print(target, expected, flush=True)

if __name__ == '__main__':
    jobs = list(files('models','Qwen/Qwen3-1.7B-Base',MODEL,'base'))
    jobs += list(files('datasets','math-ai/aime24',AIME,'aime24'))
    jobs += list(files('datasets','zwhe99/DeepMath-103K',DEEPMATH,'deepmath'))
    with ThreadPoolExecutor(max_workers=7) as pool:
        list(pool.map(fetch,jobs))
