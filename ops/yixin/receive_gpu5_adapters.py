"""Receive original GPU5 team_c0 seed 11/12 adapters (release transfer-gpu5-team20-s11-s12-20261022) using this
checkout's GitHub credentials; verifies the archive and every extracted file. No GPU jobs.
usage: python3 ops/yixin/receive_gpu5_adapters.py [--seed 11 --seed 12]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time
import urllib.parse
import urllib.request

REPO = "abcabdl/multi-rl-coop"
TAG = "transfer-gpu5-team20-s11-s12-20261022"
HERE = Path(__file__).resolve().parent / "transfer"
ARCHIVES = {line.split()[1]: line.split()[0] for line in (HERE / "ARCHIVE_SHA256SUMS").read_text().splitlines()}


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result and urllib.parse.urlsplit(req.full_url).netloc != urllib.parse.urlsplit(newurl).netloc:
            result.remove_header("Authorization")
        return result


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, action="append", choices=(11, 12))
    parser.add_argument("--root", type=Path, default=Path("/workspace/fudan/zhangrunzhe/data/imported"))
    args = parser.parse_args()
    for seed in args.seed or (11, 12):
        receive(seed, args.root / f"gpu5_team20_s{seed}")


def receive(seed, dest):
    ARCHIVE = f"gpu5_team20_s{seed}.tar.gz"
    EXPECTED_SHA256 = ARCHIVES[ARCHIVE]
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
        result = subprocess.run(["git", "credential", "fill"], input=f"protocol=https\nhost=github.com\npath={REPO}.git\n\n",
                                text=True, capture_output=True, env=env, timeout=30)
        fields = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        token = fields.get("password")
    if not token:
        raise SystemExit("No GitHub credential available. Run from the authenticated repository checkout.")
    opener = urllib.request.build_opener(SafeRedirect())

    def request(url, accept):
        return urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": accept,
                                                   "User-Agent": "gpu5-adapter-transfer"})

    with opener.open(request(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}", "application/vnd.github+json"), timeout=60) as response:
        release = json.load(response)
    assets = {asset["name"]: asset for asset in release["assets"]}
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    archive = dest.parent / ARCHIVE
    if not archive.exists() or digest(archive) != EXPECTED_SHA256:
        if archive.exists():
            raise SystemExit(f"Existing archive has a different hash; preserved: {archive}")
        partial = archive.with_name(archive.name + f".part.{time.time_ns()}")
        print(f"Downloading original GPU5 seed {seed} adapters (~200 MB)...", flush=True)
        # Redirected signed download URLs must not receive the GitHub credential.
        with opener.open(request(assets[ARCHIVE]["url"], "application/octet-stream"), timeout=120) as response, partial.open("xb") as output:
            total = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                output.write(chunk)
                total += len(chunk)
                if total % (32 * 1024 * 1024) == 0:
                    print(f"Downloaded {total // (1024 * 1024)} MiB", flush=True)
        if digest(partial) != EXPECTED_SHA256:
            raise SystemExit(f"Archive checksum mismatch; partial preserved: {partial}")
        partial.rename(archive)
    checks = (HERE / f"GPU5_TEAM20_S{seed}_SHA256SUMS").read_text().splitlines()
    expected = {line.split(maxsplit=1)[1]: line.split(maxsplit=1)[0] for line in checks}
    if not dest.exists():
        with tarfile.open(archive, "r:gz") as package:
            members = package.getmembers()
            if set(m.name for m in members) != set(expected):
                raise SystemExit("Unexpected archive members")
            for member in members:
                if not member.isfile() or not (dest / member.name).resolve().is_relative_to(dest):
                    raise SystemExit("Unsafe archive member")
            dest.mkdir()
            package.extractall(dest, members=members)
    for name, wanted in expected.items():
        path = dest / name
        if not path.is_file() or digest(path) != wanted:
            raise SystemExit(f"File checksum mismatch or incomplete destination; preserved: {path}")
        print(f"OK {name}")
    print(f"Verified seed {seed} adapter: {dest / 'checkpoints/it0020'}")
    print("Transfer only. No training, inference service or evaluation was started.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Avoid printing signed URLs or credential-bearing diagnostics.
        raise SystemExit(f"Transfer failed ({type(exc).__name__}); downloaded files are preserved.") from None
