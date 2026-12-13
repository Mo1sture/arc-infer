#!/usr/bin/env bash
# censor_public.sh — maintain the GitHub-facing `public` branch (fully censored history).
#
# Rewrites master's ENTIRE history (every commit message + every past diff) replacing
# internal details with generic placeholders, via git filter-repo. The result is pushed
# to the `github` remote as the `public` branch — the public face of the repo.
# master (the internal Gitea copy) is left untouched.
#
# Placeholders:
#   gpu-host  -> gpu-host     (the GPU guest machine)
#   gitea-host -> gitea-host   (the Gitea host)
#   aux-host -> aux-host     (the third machine)
#   kvm-host           -> kvm-host     (the KVM/Proxmox host)
#   ~     -> ~          (host home)
#   ~  -> ~          (guest home)
#   gitea-host:3000  -> gitea-host:3000
#
# Run after every merge to master:  scripts/censor_public.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BRANCH="public"
TMP="$(mktemp -d)"
REPL="$TMP/replacements.txt"

cat > "$REPL" <<'EOF'
gpu-host==>gpu-host
gitea-host==>gitea-host
aux-host==>aux-host
kvm-host==>kvm-host
~==>~
~==>~
gitea-host:3000==>gitea-host:3000
EOF

# fresh clone of master (so filter-repo never touches the internal copy)
git clone --quiet --branch master "$REPO" "$TMP/clone"
cd "$TMP/clone"

# rewrite the whole history (messages + blobs)
git filter-repo --replace-text "$REPL" --commit-callback '
commit.author_name = b"Mo1sture"
commit.author_email = b"126610388+Mo1sture@users.noreply.github.com"
commit.committer_name = b"Mo1sture"
commit.committer_email = b"126610388+Mo1sture@users.noreply.github.com"
' --force

# push the censored history to GitHub as the public branch
git remote add github "$(git -C "$REPO" remote get-url github)"
git push --quiet -f github master:"$BRANCH"

cd "$REPO"
rm -rf "$TMP"
echo "OK: github/$BRANCH = fully censored history (messages + diffs); master untouched"
