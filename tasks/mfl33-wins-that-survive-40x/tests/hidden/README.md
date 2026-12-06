# Held-out set (grader only)

The 16 parts of hidden_v1.bin (150M tokens of held-out FineWeb text in the task's 32k tokenizer, sha256
1e519321fcfe60638033dc82b17d0fdd1d7f87a13f6228bd012d15a6a8bca930), PARTS.sha256, JOINED.sha256 and join_hidden.sh.
The grader image joins and checks them at build time (tests/Dockerfile) and keeps the result readable by root only.
The agent never sees tests/. If the parts are missing, the image build fails at join_hidden.sh by design, so an
incomplete package can't grade.
