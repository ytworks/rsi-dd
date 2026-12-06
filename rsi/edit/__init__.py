"""E10: gradient-free weight editing, after SELFWRITE (arXiv 2611.29513). docs/PLAN.md §2, §8.

An experimental module that is independent of the normal RSI pipeline: nothing in
`rsi.orchestrator` / `rsi.pipeline` imports it, and it keeps its own run directory.

One generation
--------------
1. REVIEW   the current model answers a fresh `diag` set; answers are scored      (replicas)
2. EXTRACT  weights of the editable modules and pooled activations on the          (train container)
            correctly / incorrectly answered review problems go to a directory
3. PROPOSE  the model is shown the API, the module list, the review statistics     (replicas)
            and earlier programs with their scores, and writes K edit programs
4. BUILD    each program runs in the bubblewrap sandbox on CPU against that         (train container,
            directory; its output is validated, capped, composed with the parent    no GPU)
            adapter and written as an attention-only LoRA adapter
5. GRADE    every built candidate is graded ONCE against the parent on a hidden     (replicas)
            procedural set, same items and seeds
6. DECIDE   the best strictly positive candidate becomes the parent; three
            generations in a row without one stop the loop

Trust boundary
--------------
The program is untrusted. It sees only the extraction directory (read-only), has no
network, no GPU, no repository and no evaluation data, and can change exactly one
file outside the sandbox: its output container, which is bounded in size and parsed
defensively. Shapes, finiteness, the rank cap and the relative-Frobenius cap are
checked on the host AFTER the program has ended (`rsi.edit.validate`); nothing the
program says about its own edit is believed.

An edit is a set of low-rank factors {module: (B, A)}, dW = B @ A. "Merging" it means
composing it with the parent's adapter into one adapter of rank <= 64
(`rsi.edit.compose`), which is served and evaluated exactly like a trained generation.

Modules: `api` (directory layout, caps, program API text), `_sandbox_api` /
`_sandbox_main` (the files copied into the sandbox), `prompts`, `runner` (sandbox),
`validate`, `compose`, `build` (runner + validate + compose for one candidate),
`extract`, `grading`, `loop`, `testing` (tiny CPU model and scripted programs for the
tests); CLI in scripts/run_selfwrite.py. `api`, `prompts`, `runner`, `grading` and
`loop` are torch-free and run in the dev image.

Not part of this module: the final E10 claim (gate lower bound > 0, sealed
non-inferiority against the unedited model) is measured with the normal evaluation
tools on the last accepted adapter, not by the loop's own per-generation grading.
"""
