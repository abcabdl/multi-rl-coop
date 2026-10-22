"""Receive the original GPU5 adapter using this checkout's GitHub credentials. No GPU jobs."""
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
TAG = "transfer-gpu5-team20-s10-20261022"
ARCHIVE = "gpu5_team20_s10.tar.gz"
EXPECTED_SHA256 = "cd09b32af96f58c346a5638f7b575940c6cbdc1b04adc84737a7e59fa9fee519"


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
    parser.add_argument("--dest", type=Path, default=Path("/data/fd/zhangrunzhe/imported/gpu5_team20_s10"))
    args = parser.parse_args()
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
    dest = args.dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    archive = dest.parent / ARCHIVE
    if not archive.exists() or digest(archive) != EXPECTED_SHA256:
        if archive.exists():
            raise SystemExit(f"Existing archive has a different hash; preserved: {archive}")
        partial = archive.with_name(archive.name + f".part.{time.time_ns()}")
        print("Downloading original GPU5 adapters (~330 MB uncompressed)...", flush=True)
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
    checks = Path(__file__).with_name("GPU5_TEAM20_SHA256SUMS").read_text().splitlines()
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
    print(f"Verified adapter: {dest / 'checkpoints/it0020'}")
    print("Transfer only. No training, inference service or evaluation was started.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Avoid printing signed URLs or credential-bearing diagnostics.
        raise SystemExit(f"Transfer failed ({type(exc).__name__}); downloaded files are preserved.") from None
