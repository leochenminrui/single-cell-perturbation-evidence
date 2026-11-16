# Optimizer amendment

Recorded 2026-09-29T03:19:50.225516+00:00

Optimizer-only repair after v1 outputs and ABNORMAL L-BFGS refit warnings were inspected. Same splits, features, response basis, validation grid, seed, test data, reference draws and scoring rules. Abort on fit warning; no outcome-based acceptance.

All four selected v1 MLP refits reported L-BFGS status 2 (ABNORMAL). V1 results remain in results/external. V2 uses Adam, learning rate 0.001, at most 4,000 iterations, tolerance 1e-6 and 50 no-improvement iterations, with no internal early-stopping validation split. Selection still uses the originally reserved validation targets and original architecture/regularization grid. No test performance threshold determines acceptance. Primary frozen-protocol Ridge and KNN analyses are unchanged; MLP is transparently labeled an amended analysis.

Outcome recorded 2026-09-29T03:21:24.107621+00:00: both Adam tasks stopped at the first MLP candidate because the declared 4,000-iteration convergence requirement was not met. No further optimizer tuning was undertaken. Primary trained-model analysis retains the prespecified Ridge and KNN fits, with both mean baselines. All MLP attempts and logs remain available as fitting failures; original ten-pair multiplicity divisor is retained, rather than relaxed after excluding failed fits.
