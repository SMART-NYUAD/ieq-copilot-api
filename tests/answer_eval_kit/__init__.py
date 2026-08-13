"""Answer-quality benchmark kit for the IEQ Copilot.

The gap this fills: ``router_eval`` measures the routing layer and ``retrieval_eval``
measures the retrieval layer, and nothing measures the thing the user actually reads.
An answer can be produced by a correctly-routed plan over correctly-retrieved evidence
and still state a number that is not in the evidence, drop a metric the assessment
flagged, cite a source it did not use, or be written for the wrong reader.

Modules, in the order a case flows through them:

    cassette   frozen record/replay of the sensor API + the clock, so a score is re-runnable
    runner     drives a case through the real pipeline (same path as the HTTP endpoints)
    envelope   captures the exact evidence text the answer model was given
    scorers    deterministic scoring — everything decidable by comparison
    judge      the LLM-as-judge subsystem, for what is not
    stats      intervals, agreement, PPI, FDR
    report     scorecards and the run artifact

Entry point is ``tests/answer_eval.py``, which is network-dependent by design and
therefore deliberately not ``test_``-prefixed.
"""
