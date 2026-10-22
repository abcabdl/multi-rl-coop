#!/usr/bin/env bash
# zrz_codex.sh: 在 yixin H100 容器里用 Codex CLI，模型走你自己的 CPA（经你在 dev 上开的 Cloudflare 隧道地址）。
#
# 凭证保护（容器多人共用、都是 root）：CPA key、GitHub token、隧道地址和 Codex 会话记录加密存在 GPFS 的 codex/vault.enc
# （openssl AES-256 + 你的密码），运行时才解密到容器本地临时目录，退出时加密写回并清掉明文。不碰 /root/.codex。
#
# 用法：  tmux new -s codex_zrz
#         bash /workspace/fudan/zhangrunzhe/codex/zrz_codex.sh     # 首次：设密码、粘贴 CPA key、填隧道地址
#         Ctrl+B 再按 D 脱离；回来用 tmux attach -t codex_zrz
# 退出：  在 Codex 里输入 /quit（或 Ctrl+C），脚本自动加密保存
# 可选环境变量：ZRZ_CODEX_DIR（工作目录，默认 /workspace/fudan/zhangrunzhe）、ZRZ_CODEX_MODEL（默认 gpt-6-astra）、
#               ZRZ_CODEX_SANDBOX（默认 workspace-write；容器里沙箱起不来时改 danger-full-access）
set -euo pipefail

ROOT=/workspace/fudan/zhangrunzhe
DIR=$ROOT/codex
VAULT=$DIR/vault.enc
WORK=${ZRZ_CODEX_DIR:-$ROOT}
MODEL=${ZRZ_CODEX_MODEL:-gpt-6-astra}
SANDBOX=${ZRZ_CODEX_SANDBOX:-workspace-write}
CODEX=$DIR/pkg/bin/codex   # 完整包（含 codex-code-mode-host、rg、bwrap），单文件版执行命令会缺组件
LOCK=$DIR/running.lock
mkdir -p "$DIR" && chmod 700 "$DIR"

if [ -z "${TMUX:-}" ]; then
  read -rp "当前不在 tmux 里，关掉网页终端 Codex 就没了（建议先 tmux new -s codex_zrz）。仍继续？[y/N] " a
  [ "$a" = y ] || exit 1
fi
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "已有一个实例在运行（$LOCK）。先 tmux attach -t codex_zrz 退出它；" >&2
  echo "若确认没在运行（比如容器重启后的残留），执行 rmdir $LOCK 后重试。" >&2
  exit 1
fi

if [ ! -x "$CODEX" ]; then  # 官方完整包，装在自己目录下
  echo "安装 Codex CLI 完整包到 $DIR/pkg ..."
  mkdir -p "$DIR/pkg"
  curl -fsSL https://github.com/openai/codex/releases/latest/download/codex-package-x86_64-unknown-linux-musl.tar.gz \
    | tar xzf - -C "$DIR/pkg"
fi
"$CODEX" --version

# 明文只放容器本地临时目录（/dev/shm 足够大就用内存，否则 /tmp），不在共享 GPFS 上
if [ "$(df --output=avail -k /dev/shm | tail -1)" -gt 2000000 ]; then BASE=/dev/shm; else BASE=/tmp; fi
# 固定路径：Codex 的会话索引记录绝对路径，路径每次变化会导致 resume 找不到会话。
# 能拿到锁说明没有别的实例在用；残留的是上次异常退出留下的旧明文，先清掉。
RUN=$BASE/zrz_codex_run
[ -e "$RUN" ] && rm -rf -- "$RUN"
mkdir -m 700 "$RUN"

read -rsp "vault 密码: " PW; echo
if [ ! -f "$VAULT" ]; then
  read -rsp "首次使用，再输一遍确认: " PW2; echo
  [ "$PW" = "$PW2" ] || { echo "两次不一致" >&2; rmdir "$RUN" "$LOCK"; exit 1; }
  read -rsp "粘贴 CPA key（不显示）: " KEY; echo
  printf '%s' "$KEY" > "$RUN/cpa_key" && chmod 600 "$RUN/cpa_key"
  : > "$RUN/cpa_url"
else
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -in "$VAULT" -pass fd:3 3<<<"$PW" | tar xzf - -C "$RUN" \
    || { echo "解密失败（密码不对？）" >&2; rm -rf -- "$RUN"; rmdir "$LOCK"; exit 1; }
fi

save() {  # 退出时加密写回 vault，并清掉明文副本和锁
  set +e
  tar czf - -C "$RUN" . | openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -out "$VAULT.new" -pass fd:3 3<<<"$PW" \
    && mv -f "$VAULT.new" "$VAULT" && chmod 600 "$VAULT" && echo "已加密保存到 $VAULT"
  rm -rf -- "$RUN"   # 只清本脚本建的临时明文目录
  rmdir "$LOCK"
}
trap save EXIT

# 隧道地址每次重启 cloudflared 都会变：回车沿用上次的，或粘贴新的
LAST=$(cat "$RUN/cpa_url")
read -rp "隧道地址（如 https://xxxx.trycloudflare.com）[${LAST:-无}]: " URL
URL=${URL:-$LAST}; URL=${URL%/}
[ -n "$URL" ] || { echo "需要隧道地址" >&2; exit 1; }
printf '%s' "$URL" > "$RUN/cpa_url"
KEY=$(cat "$RUN/cpa_key")

# GitHub token（只对 multi-rl-coop 有效的细粒度令牌）：同样存在 vault 里，只通过环境变量交给 git，不写进 /root
if [ ! -s "$RUN/gh_token" ]; then
  read -rsp "粘贴 GitHub token（只对 multi-rl-coop 的那个；直接回车跳过）: " GHT; echo
  if [ -n "$GHT" ]; then printf '%s' "$GHT" > "$RUN/gh_token" && chmod 600 "$RUN/gh_token"; fi
fi
GHT=$(cat "$RUN/gh_token" 2>/dev/null || true)
if [ -n "$GHT" ]; then
  export GITHUB_TOKEN=$GHT GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=credential.https://github.com.helper
  export GIT_CONFIG_VALUE_0='!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f'
  REPO=$ROOT/multi-rl-coop
  if [ ! -d "$REPO/.git" ]; then
    git clone -q https://github.com/abcabdl/multi-rl-coop.git "$REPO" && echo "已克隆到 $REPO" || echo "克隆失败（token 权限？），继续启动" >&2
  else
    git -C "$REPO" pull -q --ff-only && echo "已更新 $REPO" || echo "pull 失败（本地有改动或 token 失效），继续启动" >&2
  fi
fi

code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 -H "Authorization: Bearer $KEY" "$URL/cpa/v1/models" || true)
echo "连通性检查 $URL/cpa/v1/models -> HTTP $code"
[ "$code" = 200 ] || { echo "不是 200：检查 dev 上的隧道是否在运行、地址是否最新、key 是否正确。" >&2; exit 1; }

mkdir -p "$RUN/home"
cat > "$RUN/home/config.toml" <<EOF
model = "$MODEL"
model_provider = "cpa"
model_reasoning_effort = "high"
approval_policy = "on-request"
sandbox_mode = "$SANDBOX"

[model_providers.cpa]
name = "CPA via tunnel"
base_url = "$URL/cpa/v1"
env_key = "CODEX_API_KEY"
wire_api = "responses"
EOF

# 平台规定不让 AI 删除：写进工作目录的 AGENTS.md（Codex 会读），已存在则不覆盖
[ -f "$WORK/AGENTS.md" ] || cat > "$WORK/AGENTS.md" <<'EOF'
# Rules for agents on this shared machine
- Never delete files or directories (no rm, rmdir, git clean, find -delete, rsync --delete). Ask the user instead.
- Code goes in /workspace/fudan/zhangrunzhe, large data in /data/fd/zhangrunzhe. Do not touch other users' folders.
- Do not open SSH connections, tunnels or listening ports; ops monitors them.
- Stop multi-GPU jobs with Ctrl+Z then kill %<job>, not Ctrl+C.
EOF

cd "$WORK"
echo "启动 Codex：模型 $MODEL，工作目录 $WORK，沙箱 $SANDBOX。"
CODEX_HOME=$RUN/home CODEX_API_KEY=$KEY "$CODEX" --no-daemon "$@"
