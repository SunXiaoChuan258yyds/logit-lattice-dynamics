# WikiText target uncertainty and dependence
The predictions were committed as docs/JOINT_PROTOCOL.md at 2e08d112e616648a2660e175c9340d4e6e370168. Two positions in 48 articles, jointly paired in all three checkpoints. Percentile intervals resample articles. The finite optimizer and all-pivot conditional bounds are retrospective. These writer simulations and exact expectations are conditional on the saved clean logits.

Reconstruct the primary summaries from archived rows with `python experiments/joint_panel.py`. With the caches placed in `build/strong-cache`, run the following commands for each of distilgpt2, opt-125m and pythia-1b. Each writes to a separate output directory supplied by the caller.

~~~sh
python experiments/joint_panel.py --cache build/strong-cache --model distilgpt2 --dest rebuilt/joint
python experiments/joint_optimize.py --cache build/strong-cache --model distilgpt2 --dest rebuilt/joint
python experiments/dependence_check.py --cache build/strong-cache --model distilgpt2 --dest rebuilt/joint
~~~

The optimizer compares global lower witnesses against computed finite upper certificates. The all-pivot files give a separately checked candidate lower witness, upper bound, and numerical quadrature enclosures for the independent coupling. `summary.json` records the two failed primary forecasts and all five spacings/origins. `extensions.json` summarizes additional preregistration-independent results. Per-row inputs are included in the complete handoff. An offline rescoring uses the published tabular values; running it alone does not repeat full-vocabulary scans or the checkpoint projection.
