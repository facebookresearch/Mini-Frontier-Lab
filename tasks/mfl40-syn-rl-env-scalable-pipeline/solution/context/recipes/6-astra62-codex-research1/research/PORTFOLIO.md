I also compared three selection rules on the same 450 mechanically admitted versions. Each picked 220 while excluding confirmed mechanism and lineage overlap. The candidate set is the union of score-ranked and completed-spec-only shortlists. Different hashes of the same project are not multiple observations.

|Selection rule|Selected|Completed local spec evidence|Observed Qwen solves / finished on exact selection|Other endings|
|---|---:|---:|---:|---:|
|Uniform deterministic hash|220|159|30 / 30|4|
|Specification-accepted first, hash within tier|220|220|34 / 34|6|
|Difficulty combined with exact specification evidence|220|216|1 / 1|6|

This describes coverage and selection tradeoffs. Attempts did not finish uniformly, and the combined rule uses prior agent outcomes, so this is not a blind estimate of grade or of causal improvement. An original quick failure caused by a false task-author directive is excluded even when it would boost a difficulty-only score.
