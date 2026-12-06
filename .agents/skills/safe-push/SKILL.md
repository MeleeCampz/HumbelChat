---
name: safe-push
description: Git branch strategy and push rules — feature branches freely, master/main only with explicit user intent. Use before committing or pushing changes, or when asked to commit/push work.
---

# Safe push

## Branch strategy

- Default workflow: create/use a **feature branch** for changes
  (`git checkout -b feat/<short-topic>`), commit there, push freely:
  `git push -u origin feat/<short-topic>`.
- **Never push to `master`/`main` without explicit user intent.** If a push
  to a protected branch is blocked or denied by any guard/prompt, that is
  expected — report it and ask how to proceed (feature branch + PR? approve
  manually?). Never retry in a loop or route around the block.

## Commit conventions

- Prefixes: `fix(scope):`, `feat(scope):`, `chore:`, `docs:`
- One logical change per commit; test fixes get `fix(tests):`

## Rules for the agent

1. A blocked or denied push is a user decision, not an error to fix. Stop and
   ask.
2. Do not modify guard/allowlist configuration files unless the user
   explicitly asks for that specific grant.
3. If the user says "push to master", just do it — any confirmation prompt
   that appears is their authorization point.

## Pre-push checklist

1. `git status --short` — only intended files staged; never force-add
   secrets, env files, or local config directories.
2. Run the test suite if product code changed: see the `run-tests` skill.
3. Push feature branches freely; protected-branch pushes happen only when
   the user decides.
## Credentials: your normal GitHub login, never the vault token

This repo uses the **same credential as every other repo on the host** — Git Credential Manager
(`credential.helper=manager`, account `MeleeCampz`). There is no repo-local override.

**The failure that made this section (2026-12-06):** GCM had captured the **vault PAT** — the
fine-grained token that lives in `.env` (`OBSIDIAN_VAULTS`) for the Obsidian vault sync — as the
`github.com` credential. HumbleChat is public, so the token could still *read* it, but every push
ended in `remote: Permission to MeleeCampz/HumbleChat.git denied to MeleeCampz` / HTTP 403: a
fine-grained PAT's access is per repository, and that one is scoped to `HumblewoodObsidianVault`.

What was done, and what must stay true:

* the vault PAT was **erased from GCM** (`git-credential-manager erase`) — it belongs in `.env
  only, where `bot_core/vault_sync.py` embeds it in the clone URL it manages;
* **no credential is embedded in this repo's remote** (`https://github.com/MeleeCampz/HumbelChat.git`);
* the vault's own clone keeps its token in ITS remote URL (that is the documented design —
  `docs/obsidian-vault.md` §B3) — do not "clean" it, the bot's sync needs it;
* GCM now holds the normal login. If it is ever missing (or the vault token gets stored again),
  the symptom is the 403 above, and the fix is:

```bash
printf 'protocol=https
host=github.com

' | git-credential-manager erase   # drop the wrong one
git-credential-manager github login                                         # your own account
```

**Why it comes back (2026-12-06, second time):** a push inside the *vault* repo (
`data/knowledge/humblewood`) handed GCM the token embedded in that repo's URL, and GCM stores ONE
credential per host+user — so it overwrote the normal login again. The vault clone therefore has
`credential.helper = ""` (no helper at all): it authenticates from its URL, and it can no longer
write into GCM. Do not remove that line, and if the 403 ever returns, check this first:

```bash
git -C data/knowledge/humblewood config --get-all credential.helper   # must be exactly one empty line
python -c "import subprocess;print(len([l for l in subprocess.run(['git','credential','fill'],"\
"input='protocol=https\nhost=github.com\n\n',capture_output=True,text=True).stdout.splitlines()"\
" if l.startswith('password=')][0]))"                                   # 40 = normal login, 93 = vault PAT
```

Check what is stored without printing it (`git credential fill` prints the secret — hash it):

```bash
printf 'protocol=https
host=github.com

' | git credential fill | sed -E 's/^(password=).*/<redacted>/'
```
