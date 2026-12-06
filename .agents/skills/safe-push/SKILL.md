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
## Credentials: this repo does NOT use the vault token

Until 2026-12-06 `git push` here silently used the **vault PAT** — the fine-grained token that
lives in `.env` (`OBSIDIAN_VAULTS`) for the Obsidian vault sync, scoped to
`MeleeCampz/HumblewoodObsidianVault` only. It can read this repo (HumbelChat is public) and it
**cannot write it**, so every push ended in
`remote: Permission to MeleeCampz/HumbleChat.git denied to MeleeCampz` / HTTP 403.

The repo-local config now opts out of the shared credential store and keeps its own:

```
credential.helper = (empty)                        # resets the global GCM chain for THIS repo
credential.helper = store --file=.git/credentials  # a code-scoped PAT, per repo, never committed
```

Seed it once, from a terminal inside the repo (a PAT with **Contents: Read and write** on
`MeleeCampz/HumbleChat`; do NOT reuse the vault token):

```bash
printf 'protocol=https
host=github.com
username=MeleeCampz
password=<CODE_PAT>

' \
  | git credential approve
```

or simply run a `git push` once and answer the prompt — the `store` helper saves it in
`.git/credentials` (inside `.git/`, so it can never be committed or synced).

**Verify the separation** (must report "no credential supplied", not a token):

```bash
printf 'protocol=https
host=github.com

' | git credential fill   # exit 128 / prompts
```

The vault sync is unaffected: it pushes with the token embedded in the URL it reads from `.env`,
not with this repo's credential.
