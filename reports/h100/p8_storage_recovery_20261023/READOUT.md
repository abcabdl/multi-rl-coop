# P8 storage recovery

An external move of the live data/environment root interrupted both CPU queues (actual exit 1), P2 checkpoint saving in logical round 8, and P3 development evaluation. The physical root is now `/data/fd/H100_2_zhangrunzhe`; the former root is a compatibility symlink for installed environments and immutable training-contract model paths.

All final P3 seed 10/11/12 training runs already completed 20 iterations at the registered ladder-selected learning rate 2e-6. P3 resumes only unfinished development evaluation, then its registered confirm evaluation and readouts. Completed Base/Base_b endpoints and LoRA s10 L block are retained without resampling; saved-file hashes are unchanged.

P2 weights and optimizer at iteration 7 were read and hashed successfully; train/splitorder source hashes match the original contract. The interrupted round8 rollout was archived without deletion. Built-in resume loaded the iteration7 adapter and optimizer, and the service is handling new logical-round8 sampling requests. No resumed round8 optimizer result is claimed yet.

P2 remains serial on GPUs 0-3 (inference 0,1; trainer 2,3). P3 evaluation is assigned 4,5; adapter endpoints currently need GPU4, and full checkpoints use GPU5 alongside the Base service on GPU4. Release 4,5 when P3 finishes. GPUs6,7 belong to other work and are untouched.

No new scientific runs, seed changes, threshold changes, or completed-evaluation reruns were added. Preserve all originals. Durable queue and final-report sessions are active; only small sanitized records are published. Final scientific results remain pending.
