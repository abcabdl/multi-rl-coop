#!/usr/bin/env bash
# zrz_rc.sh: 在 yixin H100 容器里常驻 Claude Code Remote Control（只走出站 HTTPS，不开任何端口），
# 之后在 claude.ai/code 或手机 App 里选 "zhangrunzhe" 开会话。
#
# 凭证保护（容器多人共用、都是 root）：登录状态加密存在 GPFS 的 rc/vault.enc（openssl AES-256 + 你的密码），
# 运行时才解密到容器本地的临时目录，退出时重新加密写回并清掉明文副本。
# 默认权限模式 default（不 bypass），并禁止 rm/rmdir/git clean 等删除命令（平台规定不让 AI 删除）。
#
# 用法：  tmux new -s rc_zrz
#         bash /workspace/fudan/zhangrunzhe/rc/zrz_rc.sh       # 首次会安装 claude、引导登录、设置密码
#         Ctrl+B 再按 D 脱离（服务继续跑）
# 停止：  tmux attach -t rc_zrz，按 Ctrl+C（自动加密写回）
# 可选环境变量：ZRZ_RC_DIR（工作目录，默认 /workspace/fudan/zhangrunzhe）、ZRZ_RC_MODE（default/acceptEdits/plan）
set -euo pipefail

ROOT=/workspace/fudan/zhangrunzhe
RC=$ROOT/rc
VAULT=$RC/vault.enc
WORK=${ZRZ_RC_DIR:-$ROOT}
NAME=${ZRZ_RC_NAME:-zhangrunzhe}
MODE=${ZRZ_RC_MODE:-default}
CLAUDE=$RC/home/.local/bin/claude
LOCK=$RC/running.lock
mkdir -p "$RC" && chmod 700 "$RC"

if [ -z "${TMUX:-}" ]; then
  read -rp "当前不在 tmux 里，关掉网页终端服务就没了（建议先 tmux new -s rc_zrz）。仍继续？[y/N] " a
  [ "$a" = y ] || exit 1
fi
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "已有一个实例在运行（$LOCK）。先 tmux attach -t rc_zrz 用 Ctrl+C 停掉；" >&2
  echo "若确认没在运行（比如容器重启后的残留），执行 rmdir $LOCK 后重试。" >&2
  exit 1
fi

# 明文登录状态只放容器本地：/dev/shm 足够大就用内存，否则用 /tmp（都不在共享 GPFS 上，容器重启即消失）
if [ "$(df --output=avail -k /dev/shm | tail -1)" -gt 2000000 ]; then BASE=/dev/shm; else BASE=/tmp; fi
RUN=$(mktemp -d "$BASE/zrz_claude.XXXXXX") && chmod 700 "$RUN"

read -rsp "vault 密码: " PW; echo
if [ ! -f "$VAULT" ]; then
  read -rsp "首次使用，再输一遍确认: " PW2; echo
  [ "$PW" = "$PW2" ] || { echo "两次不一致" >&2; rmdir "$RUN" "$LOCK"; exit 1; }
else
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -in "$VAULT" -pass fd:3 3<<<"$PW" | tar xzf - -C "$RUN" \
    || { echo "解密失败（密码不对？）" >&2; rm -rf -- "$RUN"; rmdir "$LOCK"; exit 1; }
fi

save() {  # 退出时加密写回 vault，并清掉明文副本和锁
  set +e
  tar czf - -C "$RUN" . | openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -out "$VAULT.new" -pass fd:3 3<<<"$PW" \
    && mv -f "$VAULT.new" "$VAULT" && chmod 600 "$VAULT" && echo "登录状态已加密保存到 $VAULT"
  rm -rf -- "$RUN"   # 只清本脚本建的临时明文目录
  rmdir "$LOCK"
}
trap save EXIT

export CLAUDE_CONFIG_DIR=$RUN
# 禁止删除类命令（规则只是护栏，不是绝对保证；重要数据另行备份）
cat > "$RUN/settings.json" <<'EOF'
{
  "permissions": {
    "deny": ["Bash(rm)", "Bash(rm *)", "Bash(rmdir *)", "Bash(shred *)", "Bash(unlink *)",
             "Bash(git clean *)", "Bash(find * -delete*)", "Bash(rsync * --delete*)"]
  }
}
EOF

if [ ! -x "$CLAUDE" ]; then  # 安装到自己目录下，不碰 /root
  echo "安装 Claude Code 到 $RC/home ..."
  HOME=$RC/home bash -c 'curl -fsSL https://claude.ai/install.sh | bash'
fi
"$CLAUDE" --version

if ! "$CLAUDE" auth status >/dev/null 2>&1; then
  echo "尚未登录：按提示在浏览器打开链接，用你的 claude.ai 账号登录后把授权码粘贴回来。"
  "$CLAUDE" auth login
fi

cd "$WORK"
echo "启动 Remote Control：名称 $NAME，工作目录 $WORK，权限模式 $MODE。Ctrl+B D 脱离，Ctrl+C 停止。"
"$CLAUDE" remote-control --name "$NAME" --spawn same-dir --permission-mode "$MODE" "$@"
