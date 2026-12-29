# Project instructions

- Every feature added to this project must include an automated test that verifies the new behavior.
- Do not consider a feature complete until its new or updated tests pass.

## GitHub workflow

- Manage work through GitHub issues, pull requests and the project board. The repository is public, so keep private details out of all of them.
- Make every change to `main` through a pull request containing only that change.
- Have Codex review each pull request with `codex review --base origin/main`. Do not ask the maintainer to review it.
- If Codex finds problems, address them and run the review again.
- Once the review is clean and CI passes, merge the pull request without asking the maintainer.
- The browser editor (`web/`) is on `feature/browser-editor`, not `main`. Send only the desktop part of shared fixes to `main`, and do not merge or push the browser editor unless the maintainer asks.
