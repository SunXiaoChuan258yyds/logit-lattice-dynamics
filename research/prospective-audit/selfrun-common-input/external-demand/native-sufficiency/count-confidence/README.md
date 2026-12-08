# Fixed-menu confidence from physical count messages

Both physical count messages identified every strict winner in the fourteen registered requests. This includes a joint 95% family covering the fourteen requests at both centers (28 intervals). Each augmented archive pays four extra bytes: Qwen3.5-4B uses 243,840 bytes, Flash-Next 62,340. The original count messages are recoverable byte for byte. The reader opened 188 distinct study inputs comprising those two messages, six Qwen candidate manifests and 96 forward arrays, two Flash candidate indexes and 80 candidate rows, the Flash frame and the vocabulary mapping. [Prior registration](PROTOCOL.md) · [Reader computation](intervals.json) · [Physical record hashes](archives.json).

## Simultaneous intervals

Contrasts are mean native KLD of A minus B in nats per position. Positive selects B. Both endpoints below are rounded outward. The table uses the family of 28, allowing either center to be consulted. The true native means were added only after the intervals were issued.

| Fixed request | Native A−B | Vocabulary-mean interval | Prior midrange interval | Strict choice |
|---|---:|---:|---:|---|
| qwen/target-naive | +0.000292364 | [+0.000170851, +0.000417984] | [+0.000146685, +0.000438072] | B |
| qwen/target-B-bartowski | -0.003428745 | [-0.003545131, -0.003307655] | [-0.003566051, -0.003289882] | A |
| qwen/target-U-unsloth | -0.003788573 | [-0.003913591, -0.003660480] | [-0.003940023, -0.003636792] | A |
| flash/all | +0.009140286 | [+0.009019134, +0.009260381] | [+0.008989834, +0.009292483] | B |
| flash/wiki2_r0 | +0.025795792 | [+0.025377544, +0.026220915] | [+0.025174751, +0.026420364] | B |
| flash/wiki2_r1 | -0.011240045 | [-0.011509142, -0.010980528] | [-0.011617014, -0.010864583] | A |
| flash/wiki2_r2 | +0.009834170 | [+0.009479719, +0.010210454] | [+0.009394626, +0.010320544] | B |
| flash/wiki2_r3 | +0.052910150 | [+0.052589231, +0.053247118] | [+0.052385480, +0.053451316] | B |
| flash/wiki2_r4 | -0.003344984 | [-0.003594295, -0.003106897] | [-0.003650047, -0.003052714] | A |
| flash/wiki2_r5 | +0.087746939 | [+0.087418012, +0.088078697] | [+0.087384646, +0.088106296] | B |
| flash/wiki2_r6 | +0.032092139 | [+0.031544891, +0.032638124] | [+0.031518529, +0.032661878] | B |
| flash/wiki2_r7 | -0.078950517 | [-0.079290494, -0.078629777] | [-0.079332308, -0.078577752] | A |
| flash/wiki2_r8 | -0.024597694 | [-0.024878273, -0.024326160] | [-0.025008151, -0.024191022] | A |
| flash/wiki2_r9 | +0.001156908 | [+0.000801239, +0.001504773] | [+0.000739628, +0.001558696] | B |

Each prespecified center released all fourteen requests at the 0.0001-nat threshold. Every release also identified a strict winner. The individual and one-center simultaneous versions gave the same decisions. The nearest Qwen comparison, targeted versus naive, illustrates the difference between decision precision and score precision: the joint mean-centered interval identifies the naive winner while its width exceeds 0.0002 nat. Two sources and overlapping fixed documents do not provide 28 independent coverage tests.

## Coverage and inputs

The sampling guarantee is over ideal independent writer rounding at fixed Q, for candidate files and row requests fixed independently of those coins. A compressed message can be longer or shorter on another draw. Conditioning on its observed length or searching subsequently for a particular unregistered candidate does not follow from this guarantee. The existing seeded first records and their previous scores were public before this analysis. The 95% statement follows from the concentration inequality; the physical examples verify the reader and its decisions. [Proof and finite arithmetic guard](proof.tex).

The augmented flag occupies the old eight-byte magic and the updated 32-byte SHA authenticates the new payload. The extra FP32 endpoint is the maximum active native log probability, computed from the teacher before any candidate read. The cutoff supplies the lower endpoint −16. Each native mass was already stored exactly. The reader uses the actual candidate gauge and full scalar normalizer. It does not receive an active bitmap, the unrounded teacher probabilities, a variance estimate, previous measured gap or target NLL. All coefficients in the Hoeffding radius use the entire candidate vocabulary, including entries omitted from the realized file. A two-coordinate exhaustive example in the validator gives miss probability 3/16 for an improper zero-width shortcut when both positive weights round to zero. [Separate validation](validation.json).

## Reproduction

From this directory on the archived Windows x64 UCRT replay host:

~~~powershell
python -B publish.py
python -B reader.py
python -I -S -B validate.py
python -B check_reader.py
python -I -S -B report.py
~~~

The candidate-only reader can also evaluate one future pair from manifest-bound FP32 arrays. Use its individual interval for a single fixed pair, or supply an appropriate multiplicity guarantee for a larger predeclared family.

~~~powershell
python -B reader.py --native-pair qwen.qcert A-forward.json A-array-folder B-forward.json B-array-folder
~~~

The separately registered categorical interval study also certified all 14 choices at the 0.0001-nat tolerance using each source's larger histogram. It certified 13 strict winners. [Categorical protocol](CATEGORICAL-PROTOCOL.md) · [Full eight-file comparison and single-file reader](CATEGORICAL.md).

An independent fresh operating-system write exercised the general encoder on all 383 positions of one genuine 4B chunk. The full first buyer file and its hash were committed before any of the three candidate comparisons. The buyer certified all three strict choices. [Source, generic CLI and first-message replay](live/README.md).
