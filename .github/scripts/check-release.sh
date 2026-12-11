#!/bin/sh
# Run first by `npm run release:*` (the preversion script). A release must be cut from main, in step with GitHub,
# so the version commit and its tag land on main, and must have something new since the last release. The publish
# workflow checks the branch again.
set -e

branch=$(git branch --show-current)
if [ "$branch" != "main" ]; then
    echo "Release from main: this is $branch. Run: git switch main && git pull" >&2
    exit 1
fi

git fetch --quiet --tags origin main
if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]; then
    echo "main isn't in step with origin/main. Pull (or push) first." >&2
    exit 1
fi

# The newest version tag on main. A package's first release has none.
last=$(git describe --tags --abbrev=0 --match 'v[0-9]*' 2>/dev/null || true)
if [ -n "$last" ] && [ "$(git rev-list --count "$last..HEAD")" -eq 0 ]; then
    echo "Nothing to release: main has no commits since $last." >&2
    exit 1
fi
