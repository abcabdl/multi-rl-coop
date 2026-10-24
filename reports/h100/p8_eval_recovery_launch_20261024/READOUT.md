# P8 final evaluation recovery

All P3 work and all five P2 20-iteration training runs completed. P2 batch A development/confirm evaluations completed successfully. P2 batch B failed before sampling because A and B started in the same second and requested the same service output directory. The previous partial report (3b82877) correctly records that failure and skipped downstream jobs.

Service directory names now include job name, nanoseconds and shell PID. Only the previously unstarted B development evaluation, B confirm evaluation and merged readout are resumed, sequentially on GPUs0,1. No training, completed endpoint resampling, or contract/threshold changes. Existing A raw files and summaries were hashed before launch and will be verified unchanged at completion. Final small report will be pushed automatically and all resources released.
