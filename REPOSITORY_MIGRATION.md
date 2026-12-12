# AgentProofAI Repository Migration

## Identify the Active Checkout

The maintained application is the checkout containing `backend/`,
`frontend/`, `support-ticket-classification.csv`, and `docker-compose.yml`.
Its intended folder and GitHub repository name is **AgentProofAI**. Keep the
existing Python import name `app` and Uvicorn target `app.main:app`; use
`agentproof` for any future distributable package.

```text
workspace wrapper                 master, tracks the application as a gitlink
  smart-support-desk/             active application Git root, main
    backend/app/                  FastAPI, original ML, and RAG
    backend/tests/                regression and integration checks
    backend/evaluation/           retrieval fixture and measured report
    frontend/                     static AgentProofAI ticket console
    AGentProofAI/                 separate legacy Git root, main
      smart-support-desk/         older application snapshot, not a third inner repo
```

Both gitlinks have mode `160000` and neither parent has a `.gitmodules` mapping.
`git submodule status` confirms missing mappings for the wrapper and active
checkout. The nested checkout is clean and has its own history and remote.
Comparing its tip `bf7d4cc` with the active history found no merge base. Treat
both links as unmanaged embedded repositories, not reproducible submodules.
Both histories and the folder layout remain unchanged.

The archived snapshot contains matching source stubs and three matching
Joblib artifacts. Its dataset, active vectorizer, trainer, app code,
dependencies, and deployment files differ from the present application.
Preserve and review those differences separately; do not overlay archive
files onto the active checkout.

The nested checkout tracks `smart-support-desk/.env` in its current tree and
history. Do not print or copy its values into the active application. Rotate
any live credentials from that file before publishing or sharing the history.
The active checkout also tracks a rotated log (`logs/app.log.1`), and the wrapper
tracks a virtual environment. Ignore rules prevent newly staged generated
files but do not untrack files or sanitize old commits. Review logs for
sensitive data before publishing. No tracked file was removed as part of
the rebrand.

## Rename the Local Folder on Windows

Stop the API and any old Compose container named `smart-support-desk-api` that
would occupy port 8000. Close VS Code/Codex workspaces and terminals that use the
project. In a fresh PowerShell window, change to the **workspace wrapper** (the
parent of the active application) and run:

```powershell
if (Get-Command deactivate -ErrorAction SilentlyContinue) { deactivate }
$source = (Resolve-Path -LiteralPath '.\smart-support-desk' -ErrorAction Stop).Path
$target = Join-Path (Split-Path -Parent $source) 'AgentProofAI'
if (-not (Test-Path -LiteralPath (Join-Path $source 'backend\app\main.py') -PathType Leaf)) {
    throw 'Not the active AgentProofAI checkout.'
}
if (Test-Path -LiteralPath $target) { throw "Destination already exists: $target" }
Rename-Item -LiteralPath $source -NewName 'AgentProofAI' -ErrorAction Stop
git -C $target rev-parse --show-toplevel
git -C $target status --short --branch
```

This renames the active checkout without deleting its Git metadata. The
wrapper's old gitlink will still refer to the former path, and the archived
checkout moves with the app. The rename alone does not consolidate them.

Recreate the virtual environment because Windows launchers and activation
files can reference the original location. This keeps any old environment as
an ignored backup rather than deleting it:

```powershell
Set-Location -LiteralPath $target
if (Test-Path -LiteralPath '.venv') {
    if (Test-Path -LiteralPath '.venv-before-rename') { throw 'Environment backup already exists.' }
    Rename-Item -LiteralPath '.venv' -NewName '.venv-before-rename' -ErrorAction Stop
}
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-dev.txt
```

Reopen the renamed folder in your editor. Keep the original database URL and
Qdrant settings if upgrading. Adjust any external absolute paths you configured
yourself; the application's default paths are checkout-relative.

## Consolidate Only After Approval

1. Back up all three checkouts, including Git histories, refs, uncommitted
   work, and untracked unique files, to private storage. A Git bundle alone
   does not include uncommitted files and may include old secrets.
2. Choose the active Phase 2 checkout as the canonical codebase. Review the
   archived differences and credential exposure without merging the archive
   into a publishable branch. Preserve its independent history in the private
   backup.
3. With explicit approval, move the archive intact outside the active checkout
   to a separate location and remove only its stale gitlink from the active
   index. Separately resolve the wrapper gitlink; if the wrapper is no longer
   useful, leave it as a private archive and use a standalone sibling
   directory for the active repository. Verify all histories are recoverable
   before considering any cleanup of the wrapper or generated files.

## GitHub and Upstream

| Checkout | Configured origin | Tracking state |
| --- | --- | --- |
| Wrapper | `manaswi19dusane/Smart-Support-Desk-` | `master` tracks `origin/master` |
| Active Phase 2 | `manaswi19dusane/SMART_AI_DESK` | `main` has no upstream |
| Nested archive | `manaswi19dusane/AGentProofAI` | `main` tracks `origin/main` at the last local fetch |

The nested remote is the name-matching candidate, not a verified publishing
target for the active branch. GitHub access and the current remote branch
tips were not verified. Because these histories differ, do not set upstream
to the nested remote or push the active branch over it just to get the name
right. Confirm the canonical repository and how to preserve both histories
with the owner first.

After that approval, use the chosen repository's **Settings > General >
Repository name** to rename it to `AgentProofAI`, if the name is available.
Do not rename another repository into the existing name-matching repository.
See [GitHub's repository rename instructions](https://docs.github.com/en/repositories/creating-and-managing-repositories/renaming-a-repository).
If approved, set the active checkout's origin to the verified URL and inspect
the intended branch before setting tracking:

```powershell
git remote set-url origin https://github.com/OWNER/AgentProofAI.git
git fetch origin
git log --left-right --graph --oneline main...origin/main
# Only if origin/main is the intended branch and its history is compatible:
git branch --set-upstream-to=origin/main main
```

Do not force-push or rewrite history. No URL, upstream, remote repository,
or gitlink was changed by the rebrand.
