#!/bin/sh
# Run first by `npm run release:*` (the preversion script). A release must be cut from main, in step with GitHub,
# so the version commit and its tag land on main. The publish workflow checks this again.
set -e

branch=$(git branch --show-current)
if [ "$branch" != "main" ]; then
    echo "Release from main: this is $branch. Run: git switch main && git pull" >&2
    exit 1
fi

git fetch --quiet origin main
if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]; then
    echo "main isn't in step with origin/main. Pull (or push) first." >&2
    exit 1
fi
