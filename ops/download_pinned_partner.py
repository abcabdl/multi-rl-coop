"""Download and verify the explicit official manifest; CPU/network only, no GPU use."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    args = p.parse_args()
    spec = json.loads(args.manifest.read_text())
    assert all('/' not in f['rfilename'] for f in spec['files'])
    assert sum(f['size'] for f in spec['files']) < 18_000_000_000
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    from huggingface_hub import snapshot_download
    snapshot_download(spec['repo'], revision=spec['revision'], endpoint=spec['download_endpoint'],
                      token=False, local_dir=args.output, max_workers=2,
                      allow_patterns=[f['rfilename'] for f in spec['files']])
    hashes = {}
    for info in spec['files']:
        f = args.output/info['rfilename']
        if f.stat().st_size != info['size']:
            raise ValueError(f'size mismatch: {f.name}')
        sha = hashlib.sha256()
        git = hashlib.sha1(f'blob {info["size"]}\0'.encode())
        with f.open('rb') as stream:
            while block := stream.read(8*1024*1024):
                sha.update(block)
                git.update(block)
        if info.get('lfs'):
            if sha.hexdigest() != info['lfs']['sha256']:
                raise ValueError(f'LFS hash mismatch: {f.name}')
        elif git.hexdigest() != info['blobId']:
            raise ValueError(f'Git blob hash mismatch: {f.name}')
        hashes[f.name] = sha.hexdigest()
    args.receipt.write_text(json.dumps({'complete': True, 'model': str(args.output),
        'repo': spec['repo'], 'revision': spec['revision'], 'sha256': hashes,
        'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest()}, indent=2)+'\n')
    print('downloaded and verified all files against official pinned metadata', flush=True)


if __name__ == '__main__':
    main()
