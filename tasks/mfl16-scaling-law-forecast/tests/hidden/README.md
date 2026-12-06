hidden_v1 (150M tokens, sha256 1e519321fcfe60638033dc82b17d0fdd1d7f87a13f6228bd012d15a6a8bca930): 16 parts under 19 MB,
PARTS.sha256, JOINED.sha256 and join_hidden.sh. tests/Dockerfile joins and verifies them at build, then makes this folder
root-only. The agent never sees tests/; held-out scoring streams windows to an unprivileged worker inside the grader image.
