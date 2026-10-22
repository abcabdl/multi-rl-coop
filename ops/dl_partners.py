"""Download pinned unseen-partner candidates (Phase 4.3). CPU/network only."""
import hashlib, json, os
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
ROOT = Path('/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922')
REPOS = {"phi4-mini": "microsoft/Phi-4-mini-instruct", "mistral-7b-v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
         "granite-3.1-8b": "ibm-granite/granite-3.1-8b-instruct", "falcon3-7b": "tiiuae/Falcon3-7B-Instruct"}
out = ROOT / 'v2/results/phase4_prep/partner_downloads.json'
record = json.loads(out.read_text()) if out.exists() else {}
api = HfApi()
for name, repo in REPOS.items():
    if record.get(name, {}).get("complete"):
        continue
    sha = api.model_info(repo).sha
    target = ROOT / f'models/partner-{name}-{sha[:7]}'
    try:
        snapshot_download(repo, revision=sha, local_dir=target,
                          allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "model-0*.safetensors", "model.safetensors", "tokenizer*"],
                          ignore_patterns=["consolidated*", "*.gguf", "onnx/*"])
        files = {p.relative_to(target).as_posix(): {"size": p.stat().st_size,
                 "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.stat().st_size < 50_000_000 else None}
                 for p in sorted(target.rglob('*')) if p.is_file() and '.cache' not in p.parts}
        record[name] = {"repo": repo, "revision": sha, "path": str(target), "files": files, "complete": True,
                        "source": os.environ.get("HF_ENDPOINT")}
    except Exception as exc:
        record[name] = {"repo": repo, "revision": sha, "complete": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    out.write_text(json.dumps(record, indent=1))
    print(name, record[name].get("complete"), flush=True)
