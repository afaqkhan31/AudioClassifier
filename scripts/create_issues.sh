#!/usr/bin/env bash
# Creates milestones + issues from docs/issues.tsv.  Needs the GitHub CLI logged in: gh auth login
# Usage: bash scripts/create_issues.sh
set -euo pipefail
REPO="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
for m in "M1 Core build (to 2 Dec)|2026-12-02" "M2 Experiments (to 7 Dec)|2026-12-07" \
         "M3 Report and polish (to 12 Dec)|2026-12-12" "M4 Submit (14 Dec)|2026-12-14"; do
  title="${m%%|*}"; due="${m##*|}"
  gh api "repos/$REPO/milestones" -f title="$title" -f due_on="${due}T23:59:00Z" >/dev/null || true
done
while IFS=$'\t' read -r title milestone label body; do
  [ "$title" = "title" ] && continue
  gh issue create --title "$title" --milestone "$milestone" --label "$label" --body "$body" || true
done < docs/issues.tsv
