# Shared-readout experiment

The full 63-coordinate response matrix predicted recovery of a small imposed readout perturbation on 96 unseen Brown and Cornell documents. It reduced signed-logit RMSE by 86.8–93.6% relative to preserving the feature and categorical response marginals separately. The test-tuned common contraction, independent-row rates and smooth-softmax temperatures also had greater RMSE in every registered cell. Exact nonlinear mean-field reintegration was more accurate than the single-matrix predictor in all four cells. Results concern controlled readout perturbations with a frozen Pythia-14m encoder. [Protocol](SHARED_PREREG.md) · [Paper table and interpretation](../paper/shared-results.tex) · [Numerical outcomes, all competitors and intervals](../results/shared/scores.json)

## From the theorem to the experiment

Averaged-operator theory provides the general nonexpansive iteration and contraction tools. The categorical step here is to prove that the Jacobian of the rounded map $I-hq$ is doubly stochastic for arbitrary grid crossings and shared features. A three-class example has an exact pair of nonreal eigenvalues despite contraction. The feature-categorical product baseline uses the same structural independence approximation common in Kronecker-factored curvature methods. Our response is the actual STE mean-update derivative; it can be nonsymmetric, so usual covariance or Fisher interpretations require different hypotheses. [Combettes and Yamada](https://doi.org/10.1016/j.jmaa.2014.11.044) · [Martens and Grosse](https://proceedings.mlr.press/v37/martens15.html) · [Proof and exact example](../paper/shared-proof.tex)

The encoder has one fixed public revision. The shared head uses 768 natural training contexts; 384 contexts from different documents are used for evaluation. Two widths and eight paired phase seeds produce 1,024 branch updates, with 64 stratified integer softmax evaluations per context and update, or 50,331,648 seven-class integer forward evaluations. The six recorded times include the initial pulse. The archive stores projected features, grouped labels and numerical trajectories. It contains no source passages or original next-token IDs. [Encoder and train-only forecast](../forecasts/shared/manifest.json) · [Validation selection and locking revision](../results/shared/manifest.json)

## Reproduce

From the repository root, NumPy suffices for the proof checks and scoring commands below. The independent checker enumerates all phase cells using interior points, calculates the three-class conjugate pair in rational arithmetic, verifies disjoint train/validation IDs, and rebuilds signed-logit errors, test-oracle scaling and crossed intervals from the stored paths.

```sh
python experiments/shared_checks.py --measurements
python experiments/shared_score.py --out reproduced/shared/scores.json
```

Re-extraction requires PyTorch, Transformers, the pinned Pythia-14m snapshot and the two original NLTK corpus ZIPs. The staged commands below refer to the publicly committed protocol and the later committed training-only forecast. Run in a disposable checkout when preserving the archived artifact bytes matters. The ZIP timestamps of a regenerated NumPy archive can differ across environments, so compare numerical arrays rather than requiring equal regenerated container bytes.

```sh
python experiments/shared_experiment.py forecast --lock dc7660fba1cd01345616aeb9026c4bd383e7863d --model-dir PATH_TO_PYTHIA --corpora-dir PATH_TO_ZIPS
# For the scored replication, restore the original forecast files from the second lock.
git restore --source=c6f0cae738fd7c46f073b7a122c932537304a917 -- forecasts/shared
python experiments/shared_experiment.py reveal --lock c6f0cae738fd7c46f073b7a122c932537304a917 --model-dir PATH_TO_PYTHIA --corpora-dir PATH_TO_ZIPS
```
