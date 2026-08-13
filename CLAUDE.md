# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**Run (preferred, with hot reload):**
```bash
docker compose up --build
docker compose down
docker compose logs -f rag-api
```

**Run directly:**
```bash
python rag_api_server.py 8001 0.0.0.0
```

**Install dependencies:**
```bash
pip install -r requirements-dev.txt
```

**Run all tests:**
```bash
python -m unittest discover -s tests -p "test_*.py"
```

**Run a single test file:**
```bash
python -m unittest discover -s tests -p "test_branch_model.py"
```

**Check the suite stays hermetic** (no test may reach the network):
```bash
python scripts/check_tests_hermetic.py
```

**Score knowledge retrieval against the live embedding store** (network by design):
```bash
python tests/retrieval_eval.py                # top-1 + recall@3 over golden cases
python tests/retrieval_eval.py --probe-sweep  # ivfflat recall diagnostic
python tests/retrieval_eval.py --ablate       # bge query-prefix ablation
```

**Score the end-to-end answer against a frozen snapshot** (network by design):
```bash
python tests/answer_eval.py --record aug12_afternoon   # freeze the sensor API at one instant
python tests/answer_eval.py --snapshot aug12_afternoon # deterministic scorers only (free)
python tests/answer_eval.py --snapshot aug12_afternoon --judge --budget 10   # + LLM judge
python tests/answer_eval.py --snapshot aug12_afternoon --oracle-routing      # attribution ablation
```
This is the only thing that measures what the user actually reads. `router_eval` scores the
plan and `retrieval_eval` scores the cards; neither notices an answer that states a number
absent from the evidence, drops a metric the assessment flagged, binds a citation marker to
nothing, or is written for the wrong reader. Cases live in `tests/answer_eval_cases.json`
and the machinery in `tests/answer_eval_kit/` — see its `__init__` for the module map, and
`## Answer-quality benchmark` below for why the pieces are shaped the way they are.

**Score the router prompt against the live LLM** (network by design — not part of `discover`):
```bash
python tests/router_eval.py                  # golden router cases + golden conversation
python tests/router_eval.py --router-only    # fast loop while tuning _SYSTEM_PROMPT
python tests/router_eval.py --group context  # one capability: intent|context|clarify|ui-control|diagnostic|injection
```
Run this before and after any `_SYSTEM_PROMPT` change — it is the only thing that measures the
prompt, since the unittest suite is hermetic and stubs the router out. Cases live in
`tests/router_eval_cases.json`; a fix for a routing bug belongs there as a case first.

**Primary regression suite:**
```bash
python -m unittest discover -s tests -p "test_context_resolution.py"        # follow-up resolution
python -m unittest discover -s tests -p "test_stream_metadata_parity.py"    # sync/stream metadata
python -m unittest discover -s tests -p "test_stream_error_and_sources.py"  # stream error + citations
python -m unittest discover -s tests -p "test_branch_model.py"              # branch ladder + renderer parity
python -m unittest discover -s tests -p "test_router_failure_paths.py"      # router transport/parse failures
python -m unittest discover -s tests -p "test_db_default_windows.py"        # time windows
python -m unittest discover -s tests -p "test_api_auth_and_ownership.py"    # auth + conversation ownership
python -m unittest discover -s tests -p "test_stakeholder_roles.py"         # role vocabulary, prompts, widening
python -m unittest discover -s tests -p "test_retrieval_ranking.py"         # embedding/rerank invariants
python -m unittest discover -s tests -p "test_knowledge_path_grounding.py"  # knowledge-path verdicts + row shapes
python -m unittest discover -s tests -p "test_scope_leaks.py"               # scope survives to the answer
python -m unittest discover -s tests -p "test_audience_rendering.py"        # evidence rendered per audience
python -m unittest discover -s tests -p "test_historical_window_integrity.py" # readings match the window asked for
```

`discover -p` reports "Ran 0 tests" for a pattern matching no file rather than failing, so
check the reported count when changing these.

## Architecture

Four layers execute in order per request:

1. **API layer** (`http_routes/`) — authenticates the caller, validates shape, builds `ConversationContext`
2. **Routing layer** (`query_routing/llm_router_planner.py`) — one LLM call produces a JSON `RoutePlan` (intent, slots, resolved question, clarification decision)
3. **Execution layer** (`query_routing/query_orchestrator.py`, `executors/`) — `plan_branch` maps the plan to exactly one `Branch`; a renderer runs it
4. **Response layer** (`render_sync` / `render_stream`) — emits contract-stable sync JSON or SSE frames from that same branch

### Request flow

```
POST /query or /query/stream
  → http_routes/query_routes.py          (input validation + ConversationContext)
  → query_routing/llm_router_planner.py  (LLM call → RoutePlan)
  → query_routing/query_orchestrator.py  (plan_branch → one Branch)
      ├── executors/knowledge_executor.py    (definition/general questions)
      ├── executors/db_query_executor.py     (all data questions: lookup/aggregation/comparison/anomaly/forecast)
      ├── executors/ifc_executor.py          (building-model questions)
      ├── executors/sensor_inspection_executor.py  (per-device questions)
      └── (instant branches: viewer / heatmap / download / clarify / guardrail)
  → render_sync(branch) or render_stream(branch)
  → response assembly + turn persistence
```

### ConversationContext

`build_conversation_context()` in `storage/conversation_context.py` is called once at the HTTP boundary and produces a frozen dataclass containing every view downstream components need: `effective_question`, `effective_lab`, `routing_snippet` (for the router LLM), `llm_history` (for the answer LLM), carry-over slots (`carried_metric`, `carried_time_phrase`), and the resolved stakeholder `role`. No downstream layer reconstructs context independently — they all read from this single object. Carry-over values are passed as structured `planner_hints` to executors; they are **never appended to `effective_question`**.

### Routing

The router (`llm_router_planner.py`) sends a structured JSON prompt to an Ollama LLM (with `format: "json"`, temperature 0) and parses the response into a `RoutePlan`. The LLM returns exactly one intent from a fixed taxonomy, plus the resolved question and the clarification decision.

Failures are handled by class, because they call for different responses. A **transport** failure (Ollama unreachable) is retried up to `OLLAMA_ROUTER_MAX_RETRIES`. A **parse** failure (`_RouterParseError`: unusable content, unknown intent, truncated JSON) is *not* retried — the request is deterministic, so a retry reproduces it — and is logged with the offending content. Both end in the regex fallback (`_fallback_plan`), which is **emergency-only** and covers only unambiguous structural keywords. The intent taxonomy:

- `definition_explanation` → knowledge executor
- `unknown_fallback` → knowledge executor
- `current_status_db`, `point_lookup_db`, `aggregation_db`, `comparison_db`, `anomaly_analysis_db`, `forecast_db` → DB executor
- `viewer_control` → viewer-control branch (opens a 3D view; `viewer_type` ∈ splat/ifc/pc/pano)
- `heatmap_control` → heatmap-control branch (toggles the heatmap overlay and selects its metric; `ui.heatmap_action` ∈ on/off, `ui.heatmap_metric` ∈ temperature/humidity/voc/pm25/null)
- `download_data` → download-control branch (hands the frontend the discrete parameters for the `/spaces/{slug}/metrics/{metric_type}/download-agg-summary` endpoint — `ui.download_slug`, `ui.download_metric_type`, `ui.download_start`/`ui.download_end` ISO-8601, `ui.download_interval`, `ui.download_format` ∈ csv/json — never a pre-built URL. A **metric is required**: when none is named the branch sets `ui.download_needs_metric=true` and asks a follow-up question instead of returning parameters)
- `ifc_model_qa` → IFC executor (questions *about* the BIM/IFC building model)
- `sensor_inspection` → sensor-inspection executor (questions about *individual* sensors/devices — ranking them by a metric, e.g. *"which sensor has the highest temperature?"*, and sensor health/offline status, e.g. *"which sensors are faulty/offline?"*)

Note the deliberate split between `viewer_control` and `ifc_model_qa`: *"open the IFC view"* is a UI action (`viewer_control`), while *"how many columns does the building have?"* is a question answered from the model (`ifc_model_qa`). `heatmap_control` is a sibling UI meta-action: *"turn on the heatmap and use temperature"* emits a `meta` event with action + metric and returns no sensor values. `download_data` is another sibling: *"export the last 7 days of temperature as CSV"* resolves the time window server-side (via `extract_time_window`, mirroring the DB path so the frontend never reconstructs date ranges; **defaults to the last 24 hours** when no window is given) and emits a `meta` event carrying the discrete parameters (`download_slug`, `download_metric_type`, `download_start`/`download_end`, `download_interval`, `download_format`) for the `/spaces/{slug}/metrics/{metric_type}/download-agg-summary` endpoint — the frontend assembles the request and renders a button, not an auto-download. A metric is mandatory: if the user names none, the branch returns `download_needs_metric=true` with a follow-up question rather than parameters. The space slug defaults to `DOWNLOAD_SPACE_SLUG` and the interval to `DOWNLOAD_DEFAULT_INTERVAL`. It is distinct from `aggregation_db`: *"what was the average CO2 last week?"* is a data question (DB path), *"download last week's data"* is `download_data`. Like `viewer_control`, all three branches short-circuit before the DB/evidence layers and are LLM-routed.

**A question cannot be both an advice question and a glossary lookup.** `_parse_llm_response`
coerces `definition_explanation` to `current_status_db` whenever the plan also carries an
`analysis_mode` — advice and root-cause questions need current values to stand on. This is not a
retreat to regex: nothing here reads the question. It resolves a **contradiction between two
fields the LLM itself filled in**, in favour of the one it gets right. The prompt already forbids
the combination in four places, including the literal sentence *"An advice question is NEVER
`definition_explanation`"*, and the model emitted both anyway for *"what would you say about
these results? what should I do next?"* — which sent an advice follow-up down the knowledge path.
Same lesson as the definite article: a fifth restatement changes nothing. The reverse coercion is
unavailable, because most DB intents are legitimately mode-less, so an intent cannot tell you the
mode was wrong. Cases live in `tests/router_eval.py` group `context`.

**The knowledge path's grounding pre-fetch is a query too, and must carry the plan.**
`_fetch_live_sensor_data` built `planner_hints` by hand and omitted `metric_scope` and
`analysis_mode`, so `plan_metrics` fell back to inferring the scope from question text —
discarding a decision the router had already made correctly. Combined with the misroute above:
a follow-up planned at scope `air_quality` arrived with the scope dropped, was re-inferred as
`named` over the router's `metrics` (`["ieq", "co2"]`), and `named` expands IEQ to **all four**
sub-indices — so *"what should I do next?"* after an air-quality answer came back leading with
the lighting score. The scope was correct the whole way until this one call threw it away. Any
new pre-fetch that stands in for a planned query forwards the same hints, `role` included.

**The router is asked only for the intent of these three branches, not for their parameters.** Which 3D view, heatmap on/off and its metric, and the export format/metric/interval are closed vocabularies that map deterministically from wording, so `_parse_llm_response` derives them from the plan's `resolved_question` via the alias maps in `llm_router_planner.py` (`_infer_viewer_type`, `_infer_heatmap_action`/`_infer_heatmap_metric`, `_infer_download_format`/`_infer_download_metric`/`_infer_download_interval`). Reading `resolved_question` rather than the raw question is what keeps elliptical requests working — *"export that as a csv"* resolves because the router already rewrote *"that"* into the metric. This is not a retreat to regex routing: the intent is still LLM-decided, and coreference stays in the one field only the LLM can fill. Adding a new UI parameter means extending its alias map, not the system prompt.

### IFC executor

`executors/ifc_executor.py` answers questions about the BIM/IFC building model. `ifc_model/ifc_store.py` is a dependency-free STEP/ISO-10303-21 parser (no `ifcopenshell`) that extracts grounded facts — units, spatial hierarchy, storey elevations, an element inventory, per-element dimensions/properties, and materials — from the IFC file (default `smart.ifc`, override with `IFC_MODEL_PATH`). Parsed facts are cached by file mtime+size. The executor feeds those facts to the answer LLM with a strict "answer only from the model, never fabricate" directive; if the LLM is unreachable it returns a deterministic summary built from the parsed counts.

`ifc_model/ifc_geometry.py` resolves geometry into **world space** for measurements: it composes each element's `IfcLocalPlacement` chain (and `IfcMappedItem`/`IfcRepresentationMap` transforms) and projects BREP vertices and extruded-solid profiles to compute the overall world-coordinate bounding box (`dimensions`) and slab floor-plate polygon areas. From those, `ifc_store` derives **architectural metrics** (`architectural_metrics`): Gross Internal Area (GIA ≈ sum of floor-plate areas), footprint area, perimeter, floor-to-floor height, gross internal volume, wall thickness, and storey/envelope counts. A naive bounding box over raw points is deliberately avoided (it mixes local and world coordinates). NIA is not computed and is reported as such rather than guessed — every figure is grounded in resolved geometry or IFC attributes/properties. Computing world geometry requires retaining all entities during the parse, so the first `ifc_model_qa` call takes a few seconds; results are cached per process.

### Sensor-inspection executor

`executors/sensor_inspection_executor.py` answers questions about *individual* sensors rather than the space as a whole. It fetches a per-device snapshot from `GET /spaces/{slug}/heatmap/metrics` (via `api_client.fetch_heatmap_metrics`), which carries each device's latest value, unit, and `latest_timestamp` per metric. It normalizes those into per-metric facts — value, unit, age, and a `stale` flag (`latest_timestamp` older than `SENSOR_STALE_HOURS`, default 24h) — then feeds a grounded textual snapshot (device listing, derived offline/stale list, per-metric ranking) to the answer LLM with a strict "answer only from the snapshot, never fabricate" directive. If the LLM is unreachable, a deterministic answer is computed from the same facts (highest/lowest ranking, or the stale-sensor list), never invented. This handles both "which sensor has the highest temperature?" (ranking) and "which sensors are offline/faulty?" (health) without the router sub-classifying. The space slug defaults to `DOWNLOAD_SPACE_SLUG`. The response is narrative-only (no structured `data` payload). Like the IFC executor, it short-circuits before the DB/evidence layers and is LLM-routed.

### DB executor

`executors/db_query_executor.py` always fetches the data first, then passes structured rows to the LLM for narrative rendering. If the LLM fails, a deterministic text fallback is returned. `metadata.llm_used` indicates whether LLM rendering succeeded.

Sensor data comes from the Smart CRG REST API via `executors/db_support/api_client.py` (`SENSOR_API_BASE_URL`), not from SQL — Postgres is used only for knowledge cards and guideline records. Forecasts are fetched from the predictions API (`PREDICTIONS_API_BASE_URL`, `_handle_forecast` in `query_handlers.py`), which serves ~6 hours ahead; no forecasting model runs in this process. The LLM only explains the returned predictions, never invents future values.

**Whether a question is about a moment or a period is not an intent.** The taxonomy answers
WHAT is being asked — one metric or many, a value or a comparison or a root cause. It does
not encode WHEN, and `point_lookup_db` / `current_status_db` describe the same thing to the
router, which picks between them roughly at random. The historical-summary path in
`_handle_point_lookup` was nonetheless gated on `intent == POINT_LOOKUP_DB`, so an arbitrary
label decided whether the answer came from a window or from a live endpoint. *"How was the
air quality on May 7?"* routed `CURRENT_STATUS_DB`, reached the multi-metric branch, and
`fetch_multi_metric_point_row` — which takes no window argument and always returns the
**latest** reading — returned an August snapshot that the response layer labelled
*"May 07, 2026"*. Three consecutive turns gave three PM2.5 figures for one day: 18.0 µg/m³
(that afternoon's live value), 14.0 µg/m³ (the 23:00 bucket reported as the day's level),
against a true daily mean of 9.19 and peak of 14.10.

The condition is now `_is_historical_window_summary_query` alone — moment-vs-period read
from the named period and the window's span, both facts. No amount of prompt tuning fixes
this class of bug, because there is nothing for the router to get right: two labels meaning
the same thing is an under-specified vocabulary, and pushing a model to choose consistently
between synonyms is the move the definite-article bug already showed does not work. Both
status intents now produce the same answer for the same question — asserted directly by
`test_the_two_status_intents_never_disagree` — and a third status-like intent cannot
reintroduce the divergence. `_window_is_closed` remains for the backstop below.

A corollary worth knowing: a **named period now always gets a period summary**, so *"how was
the air quality today?"* returns today's aggregate plus `metric_trends` rather than the
latest bucket. *"How is the air quality?"* has no named period, resolves to the one-hour
default, and still returns the live snapshot. A wide window is itself evidence that a period
was named — `default_window_hours_for_intent` gives both status intents **one hour**, so a
12-hour-plus span only arises when the question asked for one.

**A multi-metric window summary carries every metric's shape, not just the first one's.**
`fetch_multi_metric_agg_row` returns scalars — PM2.5 averaged 9.19 with a max of 14.10, and
nothing about *when* — while `_attach_time_series_context` builds a series for
`metric_alias` alone, i.e. the pack's first metric. So *"how was the PM2.5 on May 7?"* could
say the peak came at 10 PM and *"how was the air quality on May 7?"* could not, for any
metric but one. That gap is where a plausible shape gets invented: an answer described VOC
*"rising gradually through occupied hours, peaking in the afternoon"* on a day whose peak
was at 8 PM and whose cleanest stretch was 9 AM–5 PM — the reverse of the truth, and the
aggregate could not contradict it because an aggregate has no shape in it.
`_multi_metric_history` fetches the merged series (`fetch_merged_timeseries`, which the
diagnostic and comparison paths already used) and `_per_metric_trends` reduces it to
direction plus peak/trough with timestamps, per metric, each with its own unit. Reduced
rather than shipped raw: five metrics of hourly buckets is a lot of numbers to hand a model
that needs when-and-which-way, and a summary it cannot mis-add is worth more than points it
can. `rows` deliberately stays the aggregate — making it the 24 buckets would put
`readings_from_rows` back on the last bucket, which is the defect above.

`_rows_within_window` is the backstop: `execute_intent_query` drops any row whose timestamp
falls outside the window before the rows become evidence. Every handler converges there, so
it holds for endpoints and code paths that do not exist yet — the specific bug was one
branch calling a "latest reading" endpoint, but the class is any path where the window and
the data come from different decisions. Rows with no timestamp (aggregates, which describe
a window rather than a moment) pass through. Dropping rather than repairing is deliberate:
*"I have no data for May 7"* is true, today's readings labelled May 7 is a fabrication, and
it is the more confident-sounding of the two.

**Every guard that trims a window annotates the label, and they all live in one place.**
Two rules can shrink a resolved window: `_clamp_window_span` bounds the fan-out of hourly
buckets, and `_cap_window_end_at_future` refuses to query past the present. Only the first
annotated its label, and the second was scattered across six parsing branches. So a period
still in progress came back described as complete: asked on August 10th, *"the second week
of August"* resolved to Aug 8–15, was silently cut to Aug 8–10, and handed the answer LLM
the label *"second week of August 2026"* for two days of data. That is the
`_clamp_window_span` docstring's own warning — *"the answer claims a range it never read"* —
reproduced by the guard that did not follow its rule, and the same shape as the May 7th
snapshot above: a window and its label decided in different places. Both guards now run in
`extract_time_window`, and an incomplete period is labelled `(so far)`. `_resolve_time_window`
stays the raw parser; the guards are the layer above it.

**`time_windows.now()` is the only clock, for the same reason `target_tz()` is the only
offset.** Calendar-relative parsing is a function of *when the question is asked* — which
year a bare "August" means, whether a named week has finished — and the resolver used to
answer that with an inline `datetime.now()`. That left no seam, so every test covering
calendar behaviour asserted whatever the calendar said the day it was written, and each one
was a time bomb on a fuse of unknown length. `test_second_week_of_month_offsets_by_seven_days`
demanded a 7-day span for a week that, on August 10th, still had four days to run; twelve
more in `test_date_range_parsing.py` — a file whose docstring *claimed* clock independence —
were due to fail every May 1st–7th. Tests freeze the clock with `tests/frozen_clock.py`; do
not reintroduce a bare `datetime.now()` in a resolver. The whole suite has been run against
a sweep of simulated dates, which is how the May cases were found rather than waiting for May.

### Metric planning

*Which* metrics a question needs is decided once, in `executors/db_support/metric_planning.py`, and handed to the handlers as a `MetricPlan` (priority-ordered `metrics` + a `limit`; `plan.selected` is what to fetch). The router picks the family via `RoutePlan.metric_scope` ∈ `named` / `air_quality` / `ieq_index` / `comfort` / `diagnostic` / `full`; `classify_metric_scope` reproduces the choice from question text when the router LLM was unreachable — the same LLM-primary/keyword-fallback arrangement as `analysis_mode`.

The scope vocabulary is closed and the scope→metrics table lives in code: the router names a family, never a metric, so it cannot invent one and the mapping stays testable. `analysis_mode="diagnostic"` outranks a narrower scope, because a root-cause answer needs every contributing metric.

### A question's scope must survive to the answer

Two symptoms, one shape: the scope is decided correctly and then widened or relabelled downstream.

**Sub-index expansion is scope-aware.** `with_ieq_sub_indices` appends the IEQ sub-indices when
the composite is in the pack — a bare IEQ number cannot explain itself. But `ieq` also rides in
the *air-quality* pack as a summary, and expanding to all four dragged `itc`/`iac`/`iil` into
air answers; the threshold assessment then produced verdicts for them and `_METRIC_COMPLETENESS`
made reporting them mandatory. That is how *"what about the air?"* led with the lighting score.
Relevance now depends on scope (`_SCOPE_SUB_INDICES`): `air_quality` keeps `iaq` — it *is* the
air dimension — and drops the rest; `ieq_index`, `comfort`, `diagnostic` and `full` keep all four.

**Scoping the request is not enough — the sensor API ignores it.** It returns every metric
column whatever was asked for, so a correctly scoped query still came back carrying the metrics
it had excluded. `_restrict_rows_to_metrics` drops known metric columns absent from
`metrics_used`, once, before the payload, the coverage summary or the assessment read the rows.
It only removes keys it recognises as metrics, so point-lookup and aggregate row shapes
(`value`, `avg_value`) pass through untouched.

**A comfort question gets a comfort directive.** `db_response_directive` routed comfort
questions to `DB_TOOL_RESPONSE_DIRECTIVE_AIR_QUALITY_POINT_LOOKUP`, which opens *"you are
answering a current air-quality point lookup"* and says to *"center on pollutants"* — so
*"how is the comfort today?"* was answered with *"the air quality in smart_lab today is good"*.
The comfort pack was fetched correctly and then described as an air assessment. This dates to
the first commit. `DB_TOOL_RESPONSE_DIRECTIVE_COMFORT` leads with an overall comfort verdict set
by the worst dimension and covers thermal, air, acoustic and visual; it carries
`_METRIC_COMPLETENESS` for the same reason the air-quality directive does.

### Answer shape: `analysis_mode`

`RoutePlan.analysis_mode` decides how the answer is *shaped*, independently of the intent that fetched the data. `"diagnostic"` decomposes drivers; `"advisory"` leads with what to do about them. Both are LLM-decided with a keyword heuristic as the emergency path, and `"advisory"` wins when a question asks WHY and WHAT TO DO in one breath — the action is what was asked for.

`"advisory"` exists because *"how can I improve the air quality?"* and *"what would you recommend to improve VOC?"* were being answered with metric-by-metric status reports, one of them closing on "No immediate action is needed". **The cause was not a missing instruction.** Four separate prompts already said the model MUST give recommendations when asked (`SHARED_SYSTEM_PROMPT`, `PRESENTATION_STYLE_PROMPT`, `_BASE_DIRECTIVE`, `_BASE_AIR_QUALITY_POINT_LOOKUP`). Nothing upstream ever *recognised* the question as advisory, so the directive selected for it was a status directive — and the model followed that directive's structure ("provide an overall status", "include metric-by-metric interpretation") rather than the one sentence buried inside it. Probed before the fix, the advice questions scattered across `definition_explanation` (an advice question read as a glossary lookup), `current_status_db` + `analysis_mode="diagnostic"`, and one unparseable plan.

The lesson is the same one the definite-article bug taught, in a new place: **when the model ignores a rule, give the decision its own field and let it select the structure — do not restate the rule more loudly.** A fifth "you MUST provide recommendations" would have changed nothing. `db_response_directive` now checks advisory before every other directive, and `DB_TOOL_RESPONSE_DIRECTIVE_ADVISORY` suppresses the metric rundown and the missing-metric disclaimer that were crowding the advice out. The resolved flag rides `payload["response_mode"]` so `render_sync` and `render_stream` read one value instead of each re-deriving it. Cases live in `tests/router_eval.py` group `advice`; the answer-shape end of it is phase `P5` of the golden conversation, which asserts action vocabulary and excludes the "no action needed" non-answer.

### Stakeholder roles: who the answer is written for

`role` on the request declares the caller's stakeholder role — `occupant` (default),
`facility_manager`, `researcher`, `executive` — and selects the audience block spliced into the
answer model's system prompt. The vocabulary is closed and lives in `prompting/roles.py`; the
blocks live in `prompting/role_prompts.py`; `GET /roles` serves the list so a frontend does not
hardcode it.

**Role is the one signal the router is never asked for.** `intent`, `analysis_mode` and
`metric_scope` are all properties of the question and must be LLM-derived from its wording. A
role is a property of the *person*: "how is the air quality?" reads identically from an
occupant, an operator, an analyst and a director, so there is nothing in the text to infer it
from. It is declared explicitly, resolved in `build_conversation_context` as **the request's
`role`, or `DEFAULT_STAKEHOLDER_ROLE`** — nothing else — and carried on `ConversationContext`
like every other per-turn view.

**Role is per-message and deliberately stateless.** An earlier version stored the last-used role
on the conversation and inherited it when the field was omitted, which protected a client that
forgot to send it. That was dropped: it made an omitted field mean something different on turn 5
than on turn 1, so the same request body could produce two differently-shaped answers depending
on history — which makes the feature impossible to experiment with and hard to debug. Switching
role between consecutive turns of one conversation is the normal case. Do not reintroduce
persistence here; `test_stakeholder_roles.py` asserts the column's absence.

`occupant` is the default because **the system already had exactly one persona** — `SHARED_SYSTEM_PROMPT`
hardcoded *"Write for non-technical occupants: plain language, no jargon"*. The occupant block
began as that wording verbatim, which made the feature a provable no-op; it deliberately is not
any more. "No jargon" constrains vocabulary and says nothing about *volume*, so combined with the
completeness rule below an occupant still received every fetched pollutant with its value — the
researcher's answer in friendlier words. Occupant now says name as few metrics as the question
allows and never use an index acronym. **This changes default behavior for callers who send no
role**, which is the intent.

**The block is spliced in one place: the system prompt.** Not also into the DB response
directives — that is how the advisory bug started, with four prompts repeating an instruction
until the model followed none of them. `get_shared_prompt_template(directive, role)` covers the DB
and knowledge paths; the IFC and sensor-inspection executors hand-write their own system prompts
and take `role_addendum(role)`. Instant branches (viewer/heatmap/download/clarify) make no model
call, so role is a no-op there but is still echoed in metadata.

**The role block is the only place that decides whether to volunteer an action**, and that rule
was paid for. `facility_manager` says to give the intervention unasked; five clauses elsewhere
said to withhold action guidance — two in `PRESENTATION_STYLE_PROMPT` (embedded in *both* the
system prompt and every directive suffix, so it landed twice), one in `SHARED_SYSTEM_PROMPT`, two
in the DB directives — and two of the five appeared *after* the role block. The role lost. Worse,
the model recited an instruction into a user-facing answer: *"No action needed unless the user
asks for recommendations."* The clauses were deleted and each block now states its own policy.
`test_stakeholder_roles.py` asserts the assembled prompt contains none of them, for every role.
Do not add a rule about recommendations to any other prompt file.

**A sensor reading cannot tell you what a person is doing.** Answers closed on *"the building
operations team is monitoring the situation and will investigate potential sources"* and
*"the system is monitoring it, and no immediate action is needed"*. Nothing in the evidence
said either, and both are the kind of claim a reader acts on by **not** acting. It is a
reassurance-shaped gap being filled: the answer has just reported a problem and reaches for
the sentence that resolves it. `_INVARIANT` now forbids asserting that anyone has acted, is
acting, has been notified, or plans to act — while explicitly preserving *recommending* that
someone look into it, which is what `executive` and `facility_manager` are for. *"Worth having
facilities check the ventilation"* is a suggestion the evidence supports; *"facilities are
checking the ventilation"* is a fact this system does not have. Stated once, in the shared
invariant, for the same reason as everything else in this section.

**Role may widen the data fetched, never narrow it.** Only `researcher` widens, and the widening
is a *union* with the full pack rather than a swap to it (`_WIDENING_ROLES` in `metric_planning.py`).
That distinction is load-bearing: `SCOPE_COMFORT` is ten metrics and `SCOPE_FULL` is eight, so a
promote-to-full would silently drop `itc`/`iaq` — the same failure as the comfort comparison that
lost `sound` and `light`. A union cannot lose a metric however the packs are later edited. A named
metric stays named for every role.

**Widening gives more of the same subject, never a different one.** `SCOPE_AIR_QUALITY` and
`SCOPE_IEQ_INDEX` are *topical* — they name what the question was about — so `_TOPICAL_SCOPES`
excludes them from the union. A researcher asking *"how is the air quality today?"* was getting
the air pack unioned with `SCOPE_FULL`, and the answer closed on *"all other metrics (humidity,
temperature, sound, light) are within range"*: acoustics and illumination reported in reply to a
question about air. Same shape as the sub-index expansion bug, one layer up — the pack was widened
behind a correctly-scoped question. Wanting more rigour is not wanting a different topic, and the
air pack already *is* the complete air answer, so there is nothing in-subject left to add.
`SCOPE_COMFORT`, `SCOPE_DIAGNOSTIC` and `SCOPE_FULL` keep the union: they span every dimension by
construction, so nothing the full pack adds is off-topic there. Narrowing is still impossible —
the pack is returned intact.

**What differentiates the roles is the question each reader is actually asking**, not adjectives.
A first version differed mostly in tone and produced four answers that read alike. `facility_manager`
answers *do I need to intervene, and what do I check* — it names the plausible physical cause and
the confirming check (filter loading, damper position, AHU schedule, humidifier setpoint, lamp
failure) and states the intervention or its absence unasked, explicitly superseding the
presentation rule that withholds action guidance. `researcher` wants trends and **every** applicable
guideline, not just the governing one. `executive` wants *is everything alright, or is there an
alarm* — warm, ~60 words, naming who should look at it rather than what to do. `occupant` wants
*does this affect me* — as few metrics as possible, no index acronyms, every number translated into
what they would notice.

**Role never buys a shorter answer at the cost of a metric — and that boundary had to move.**
`_METRIC_COMPLETENESS` used to require every fetched pollutant appear with its value and unit,
which is what made the occupant answer a rundown; no role block could override a directive. The
rule now distinguishes what it was actually protecting from what it incidentally mandated: a metric
flagged **EXCEEDS / NEAR / not rated must appear**, absolutely, for every audience and whatever the
word cap, while metrics comfortably within range may be accounted for collectively ("everything
else is within range" — itself a claim that must be true). The PM2.5 bug stays fixed: 17.86 µg/m³
against WHO's 15 is `EXCEEDS`, and VOC with no comparable threshold is `not rated`, so both are
still mandatory. What is no longer mandatory is reciting the readings that were fine, which was
never what protected against the omission. Every role block, occupant included, carries the clause
scoping "fewer metrics" to the within-range case.

`metadata.role` / `role_source` (`request` | `default`) / `role_fallback_used` are emitted from `_branch_metadata`, so sync
and stream cannot disagree. An unrecognised role degrades to the default rather than returning 400
— a client bug should not fail the query — but `role_fallback_used` keeps it visible.

Because the router prompt is not touched, `tests/router_eval.py` is unaffected and needs no cases.

### Metric completeness in an assessment

An air-quality assessment **must report every pollutant the Threshold Assessment flags as EXCEEDS, NEAR, or not rated** — absolutely, whatever the audience or word cap — the verdict is set by the **worst** metric rather than the best, and a metric whose threshold is missing (or given in units the reading cannot be compared against) is still reported as such. Pollutants comfortably within range may be accounted for collectively rather than listed individually; that concession is what lets the `occupant` and `executive` roles be brief, and it was carved out only after establishing it does not touch the omission below (PM2.5 over WHO's limit was `EXCEEDS`, VOC was `not rated` — both remain mandatory). "Everything else is within range" is itself a claim and must be true of every metric it covers. `_METRIC_COMPLETENESS` in `prompting/db_prompts.py` carries these rules and is attached to the two directives that render an overall assessment — deliberately *not* to `_BASE_IEQ` (an IEQ ask wants the score family) or `_BASE_POINT_LOOKUP` (one named metric was asked for).

This exists because *"how is the air quality today?"* answered with CO2, IAQ, humidity and the comfort sub-indices and called the air "good, no signs of pollutant buildup" — while PM2.5 sat at 17.86 µg/m³, above the WHO 15 µg/m³ 24-hour guideline **in its own Citation Sources**, and VOC at 0.222 ppm. Router, metric pack and executor were all correct: both metrics were in the payload with `has_full_coverage: true`. The prompt gave the model discretion ("only the most important metric-by-metric interpretation") under a hard brevity cap ("at most 2 short bullets", "under 90 words") and never said a metric may not be dropped — so it kept the flattering ones. Brevity now explicitly yields to completeness in `PRESENTATION_STYLE_PROMPT`; if you re-tighten that cap, this regresses.

A second defect made VOC the cheapest metric to drop. Its guideline records were stored under the legacy key `tvoc` while `guideline_store.get_thresholds_for_metrics` looks up `voc`, so VOC really had no retrievable threshold — and an uncited numeric claim is discouraged elsewhere in the prompt, so the model preferred silence. The deployed CHECK constraint had drifted the same way (permitting `tvoc`, forbidding `voc`, the reverse of migration 002). `storage/migrations/003_normalize_voc_guideline_metric.sql` replaces the constraint and normalises the rows; `test_air_quality_completeness.py` compares the seed's metric keys against migration 002's CHECK so that drift cannot return silently.

**VOC thresholds exist in two units on purpose.** The Atmocube (Sensirion SGP41) reports TVOC in **ppm**, range 0–3, while every published TVOC threshold is in µg/m³ — so before this there was nothing to classify a VOC reading against, and the answer either went silent on VOC or borrowed another metric's threshold. Four companion records restate the same standards in ppm using the conversion published for TVOC sensor readings, **4.9 µg/m³ per ppb**: RESET Air Grade A and WELL v2 A04 500 µg/m³ → `0.102 ppm`, UBA/Seifert hygienic 300 µg/m³ → `0.061 ppm`, UBA/Seifert precautionary 950 µg/m³ → `0.194 ppm`. That factor is corroborated internally — 300 µg/m³ → 0.061 ppm reproduces the top of the 0.05–0.063 ppm band this system already treated as the VOC comfort range. The mass-based records are kept: they are what the standards actually publish, and the ppm figures are **derived**, which every one of their `claim_text` and `caveat_text` fields states. Note the sensor is ethanol-calibrated, TVOC is a summed indicator, and its mass/volume relationship depends on the compound mix — so these are comparison aids, not compliance limits.

**WHO publishes no TVOC guideline, and the 300 µg/m³ band edge is Seifert's.** It was seeded
as *"WHO Indoor Air Quality Guidelines: Selected Pollutants 2010, Chapter 7: Total VOCs"* in
both units. That document covers nine named pollutants — benzene, carbon monoxide,
formaldehyde, naphthalene, nitrogen dioxide, PAHs, radon, trichloroethylene,
tetrachloroethylene — and states no TVOC value anywhere; its Chapter 7 is radon. The
300 / 300–1000 µg/m³ banding is **Seifert's five-level TVOC scheme**, applied by the German
Committee on Indoor Air Guide Values (UBA), which this seed already cited correctly at the
950 µg/m³ level. Not a cosmetic mislabel: at 0.061 ppm it was the lowest VOC threshold in
the table, so strictest-applicable made it the **governing** source for every VOC verdict
the system produced, each one attributed to a body that never published the number. Migration
006 deactivates the two rows (`is_active = FALSE`, not deleted — anything already persisted
that cites them keeps a resolvable record); `UBA_TVOC_HYGIENIC`/`_PPM` carry the same figures
with the right attribution. `test_air_quality_completeness.py::GuidelineAttributionTests`
asserts no VOC threshold names WHO. The lesson generalises past VOC: a seeded citation is
evidence like any other, and *"which body actually published this number"* is checkable
against the publisher's own page.

### Knowledge-card retrieval

Cards are retrieved by vector similarity (`search_knowledge_cards` in
`executors/knowledge_executor.py`) over `env_knowledge_card_embeddings`, then reranked by a
small card-type nudge. `BAAI/bge-large-en-v1.5` (1024-dim) produces the vectors.

**Query and passage embeddings are not the same call.** bge is trained with an asymmetric
retrieval objective: the query side carries an instruction prefix, the passage side does not.
`embed_query()` applies it, `embed_texts()`/`embed_documents()` do not. Every retrieval path
must use `embed_query`; anything stored must use the passage side. Mixing them is the
documented misuse and costs ranking quality on exactly the short questions this system gets.

**There is no ANN index, deliberately.** `env_knowledge_card_embeddings_embedding_idx` was
built `WITH (lists = 100)` over 55 rows — about 0.55 vectors per list, so most lists were
empty. An ivfflat scan visits only `probes` lists and reports the shortfall as *fewer rows*,
never as an error. Measured: `probes=1` (the Postgres default) returned **zero** rows for a
LIMIT-5 query; `probes=10` (what the code set) returned the wrong cards at similarity 0.483;
`probes=100` returned the right ones at 0.629. Migration 004 drops it. At this corpus size an
exact scan is microseconds and always correct. Do not add an index back until the corpus is
in the tens of thousands of rows, and then prefer HNSW, which has no `lists` to get wrong.

**The rerank nudge breaks ties; it does not decide ranking.** Real similarities span roughly
0.45–0.65. The original nudges reached ±0.7 — several times that spread — so `card_type`
outranked the embedding outright and a barely-related interpretation card beat an
exactly-on-topic explanation card by a fixed margin. Nudges are now capped by
`_MAX_PRIORITY_NUDGE` (0.10) and `test_retrieval_ranking.py` asserts it.

**Retrieval is measured, not assumed.** `python tests/retrieval_eval.py` scores golden cases
(`tests/retrieval_eval_cases.json`) as top-1 and recall@3; `--probe-sweep` reprints the
ivfflat diagnostic above and `--ablate` measures the query prefix. It is network-dependent by
design and is not part of `unittest discover`, the same arrangement as `tests/router_eval.py`.
A retrieval bug belongs there as a case first. The corpus scored **3/17 top-1 before this
work and 16/17 after**; the one remaining failure is recorded in the cases file as a known
bi-encoder limitation on two near-duplicate cards rather than quietly dropped.

**Card metric names are the registry's names.** `voc` and `sound`, not `tvoc`/`noise`
(migration 005), matching `executors/metric_registry.py` and the guideline records that
migration 003 already normalised. Two evidence stores disagreeing about what a metric is
called cannot be joined or reasoned about together.

**The weights are a build-time asset, not a request-time one.** `SentenceTransformer(model_name)`
resolves a hub id over the network, and the model cache in `storage/embeddings.py` is
per-process — so every uvicorn `--reload` restart re-resolved it, and a container recreated by
`docker compose up` had no cache to resolve against at all, re-pulling ~1.3 GB. The Dockerfile
now runs `scripts/download_embedding_model.py` at build time into `/opt/models`
(`EMBEDDING_MODEL_DIR`), and `resolve_model_source` hands `SentenceTransformer` that directory
instead of the hub id — loading from a directory that exists never touches the network. It is
baked under `/opt` rather than `/app` because compose bind-mounts `./:/app` and would shadow it,
and copied *before* the application code so a code edit does not invalidate the layer. With no
local copy the hub id is still returned, so a fresh checkout works unchanged; it just pays the
download once per process.

Add cards with `python -m storage.seed_knowledge_cards` (`--list` to preview). It inserts by
title, so it is safe to re-run.

### Threshold verdicts are computed, not prompted

`executors/db_support/threshold_assessment.py` resolves, per metric, which threshold applies, whether the reading is over it, and which citation index carries it. The result is rendered as a `## Threshold Assessment (computed — authoritative)` section built once in `_build_db_context_data`, so sync and stream cannot disagree, and the directives tell the model to state those verdicts as given and never introduce a threshold number that is not in that section.

The comparison moved out of the prompt because the model could not do it. Measured on real answers it got the direction roughly right and the attribution wrong, and under a stronger prompt it invented numbers: PM2.5 17.2 µg/m³ "above the EPA daily standard" (EPA's is 35; WHO's 15 is what was exceeded); VOC 1.25 ppm reported as "0.64 ppm, below RESET Air Grade A threshold of 0.8 ppm" when RESET Grade A is 0.102 ppm here — over twelve times the limit, with neither number real; IAQ 0.0, the worst value on a 0–100 higher-is-better scale, described as "consistent with low pollutant levels". Tightening the prompt made it worse, which is what settled the design.

Four rules earn their place, each from a wrong answer:

- **A threshold only applies in the reading's own unit.** VOC reads in ppm and most TVOC limits are in µg/m³; crossing that gap needs a molar-mass assumption, so a metric with no threshold in its unit is `unrated`, never guessed.
- **Unit spellings are folded.** The registry writes PM2.5 as `μg/m³` (U+03BC) and the seed as `µg/m³` (U+00B5). They render identically, and a naive comparison silently concludes the metric has no threshold.
- **An indoor reading is graded against an indoor standard.** WHO's Global Air Quality Guidelines and EPA's NAAQS are *ambient* standards — both records say "outdoor" in their own caveat text, which the assessment never sees — so `_AMBIENT_SOURCE_KEYS` demotes them. They decide only a metric no indoor standard covers, and the verdict line then says the figure is an outdoor one applied for reference. PM2.5 had only those two records, so every indoor PM2.5 verdict was graded against outdoor air and strictest-wins picked WHO's 15 µg/m³ every time; `RESET_AIR_V2_PM25` (12 µg/m³, Grade A occupied hours) and `WELL_V2_A01` (15 µg/m³) are the indoor limits and now govern. ASHRAE is deliberately not among them: 62.1 requires the *outdoor* air brought in to meet the NAAQS and specifies filtration, but publishes no indoor PM2.5 concentration limit — asserting one would be the same false claim the NULL-threshold ASHRAE CO2 record exists to prevent. Keying by `source_key` rather than inferring from wording means adding an indoor standard demotes the ambient one automatically.
- **A published standard outranks a research guide value.** `citation_tier` `regulatory` wins over `research`/`internal` before strictest-wins runs. RESET Air Grade A and WELL v2 set TVOC at 0.102 ppm; Seifert's hygienic band edge is 0.061 ppm, so strictest-alone made a *hygienic* figure — explicitly not health-based, and not something a building is assessed against — govern every VOC verdict ahead of the two standards that are. Research records stay in the pool and still govern a metric no standard covers; they just stop outranking one that does. Applied after the indoor filter, so a regulatory *outdoor* limit cannot be promoted over an indoor one.
- **The strictest applicable threshold governs**, so a clean verdict cannot be bought by quoting the most permissive standard. It applies *after* the indoor and tier filters, so neither a strict outdoor limit nor a strict guide value can outrank a standard that applies.
- **A threshold's averaging basis travels with its figure.** `threshold_condition` ("24-hour mean guideline", "Grade A, occupied hours") is carried through `indexed_sources` onto the rendered verdict line, and `build_numbered_sources_block` prints each source's actual published figure beside its label. Both exist because the block used to give the model a bare source name — `[14] WHO Global Air Quality Guidelines 2021 — Standard` — and then instruct it to cite a number it had never been shown. It filled the gap from memory, in the way memory does: WHO's **annual** mean of 5 µg/m³ quoted against a single day's reading, and a WHO TVOC limit rendered as "100 ppb = 0.1 ppm" when the record says 0.061 ppm. Both numbers were plausible; neither was in the evidence, so the *never state a threshold that does not appear here* rule had nothing to bite on. A limit quoted under the wrong basis is a wrong limit even when the digits are real.
- **A hard limit outranks a comfort-band edge.** `threshold_type` `max`/`min` is a limit; `range_max`/`range_min` is the top of an optimal band. 54.8 %RH is above EPA's 50 % optimal top but well under ASHRAE's 65 % limit — treating those alike flags an ordinary room. Band edges only decide when a metric has no hard limit, and then report as *outside optimal range*.

**The window's peak is graded too, because it is also in the answer.** Only the headline
value used to be. A window summary hands the model *two* numbers per metric — the mean, and
the peak, which arrives twice (`{metric}_max` on the aggregate row, `peak_value` in
`metric_trends`) — and an ungraded number is a number the model grades itself, from memory.
An occupant asking *"how is the air quality today?"* was told CO2 was *"peaking at 458 ppm
this afternoon, which is a bit above what's recommended for ideal indoor air quality"*
against RESET Air's **1000 ppm**, in a window whose computed verdict, in the same prompt,
was *within*. Nothing was wrong with the verdict; the sentence was simply about a number no
verdict covered. `peaks_from_rows` reads the peak from all three row shapes an aggregate,
a single-metric aggregate and a bucketed series produce, and `assess_metric` grades it
against the same governing threshold, carrying `peak_value`/`peak_status`. This also closes
a real miss in the other direction: a window averaging 820 ppm with a 1180 ppm peak
reported as `within` with nothing said about the breach. A metric whose peak is worse than
its mean **is no longer collapsible into "everything else is fine"** — it keeps its own line
for every audience, and the OVERALL line says so. Index metrics take no peak verdict: on a
0–100 higher-is-better scale the maximum is the day's *best* bucket.

The occupant/executive collapse is where this bit hardest, and the fix has to be computed
rather than instructed. The plain form drops values by design, so a collapsed metric was a
bare name — nothing in the prompt bound the number the answer was about to print. The
collapsed sentence now reads *"…within its recommended range, including each metric's
highest reading over the period"*, and that clause is **only emitted once every collapsed
metric's peak has actually been graded and come back within**. It is a computed claim, not
a reassurance; where the peaks are unknown, the old wording stands.

Index metrics (IEQ/IAQ/ITC/IAC/IIL) get their own vocabulary — `POOR`/`FAIR`/`GOOD` against the 0–100 bands — because nothing is "exceeded" when a score is low, and `EXCEEDS` invited the model to describe 0/100 as a breached limit rather than the worst possible score.

**The assessment is rendered for the audience.** `build_assessment_section(..., compliance_detail=)`
— resolved from the role by `role_wants_compliance_detail` — decides how the verdicts are
*described*, never what they are. `researcher` and `facility_manager` see the full form:
threshold figure, publishing body, index acronyms, one line per metric. `occupant` and
`executive` see plain wording ("is close to the recommended limit"), index scores translated
("air quality score", not "IAQ Sub-index"), and the metrics that are within range collapsed
into one sentence. `_plainify_payload` relabels the same acronyms in `## Measured Room Facts`,
which is serialized verbatim into the prompt.

This is not a second way of saying what the role blocks already say — it is the reason they
could not work. The section is headed *"COMPUTED ... authoritative: state them as given"*, so
whatever appears in it is what the model writes. An occupant block forbidding standards names
and index acronyms was competing with a block of authoritative text containing both, per
metric, for six metrics. Three rounds of prompt wording failed before the evidence itself was
scoped. Same principle as `_restrict_rows_to_metrics`: narrow the data, do not ask the model to
ignore it.

A metric flagged EXCEEDS, NEAR or not-rated keeps its own line with value and unit for **every**
audience — only what is fine is collapsed, and the collapsed sentence names every metric it
covers so the claim stays checkable. Citations survive in both forms; `[N]` is what replaces
naming the standard inline.

**Citation style:** a threshold *number* is quoted only for metrics flagged `EXCEEDS` or `NEAR`, where magnitude is the point. A metric within range says so and lets `[N]` carry the number — the frontend renders citations, so the reader can follow the source for detail instead of reading a list of limits that are all fine.

**Every path that shows a reading gets the computed section — including the knowledge path.**
It grounds definition answers in a live reading, and used to build no assessment and (because
semantic guideline search only fires for standards questions) usually no citation sources
either. Handed a number with no limit, the model judged it: one conversation reported
*"VOC at 0.08 ppm exceeds the WHO guideline (0.061 ppm)"* on the DB path and, one turn later,
*"0.08 ppm, within typical indoor ranges and considered acceptable"* on the knowledge path.
`build_knowledge_grounding` now fetches thresholds deterministically for the metrics on screen
(`get_thresholds_for_metrics`, the same call the DB path makes) and renders the same section.
It is shared by the sync and streaming knowledge paths, which had already drifted apart.

**Reading rows come in two shapes and both must normalise.** A metric pack produces one column
per metric; a single named metric produces a generic `value` column with the metric named on
the payload. Only the first was handled, so every **point lookup** — "what is the CO2?" —
normalised to `{"value": 453}`, matched no metric, and produced zero verdict lines: the
computed machinery was silently bypassed for the narrowest question in the system.
`threshold_assessment.readings_from_rows` is the one implementation both paths call. An
**aggregate** row is the same defect under a different column name — `{"avg_value": 600}` for
*"what was the average CO2 last week?"* — so every generic value column is handled together in
`_GENERIC_VALUE_KEYS` rather than one at a time.

**The citable source list is narrower than the fetched one.** `get_thresholds_for_metrics`
returns every active record for every metric on screen, and all of it used to be offered to the
model as numbered citations: 18 sources for a six-metric air answer that could honestly cite 4,
with the same standard listed once per metric *and* once per unit — "RESET Air Standard v2.1 —
Commercial Interiors, Section 4: Performance Thresholds (2021)" four times over, four different
thresholds — and a Sources panel showing eleven entries for an answer that used a handful.
`threshold_assessment.governing_records` keeps only what the assessment actually graded against:
one governing threshold per metric. The permissive twin, the wrong-unit twin and the losers of
the strictest-wins comparison are things the directives already forbid quoting, so listing them
only invited the model to reach for one. The **full** list still reaches `assess_readings`, which
needs every candidate to pick the strictest; only the citable list narrows. With no readings the
list passes through untouched — a standards question has nothing to govern, and on the knowledge
path the semantically-searched records are the answer material rather than comparators, so they
are exempt. This is why `_RESEARCHER` no longer asks for *"every applicable guideline, not just
the governing one"*: that instruction became unsatisfiable, and an unsatisfiable instruction is
an invitation to fabricate the rest.

`THRESHOLD_VERDICTS` is split out from `_METRIC_COMPLETENESS` so the knowledge directive can
take the verdict rules without the completeness rules — a definition question must not be made
to recite the whole pollutant pack.

Do not move this comparison back into the prompt. Two attempts are on record: a "cite the source that publishes the number you applied" clause produced a fabricated *"RESET Air Grade A threshold of 0.07 ppm"* and was reverted, and every prose variant left attribution wrong roughly as often as right.

Two guideline records carry a NULL `threshold_value` **on purpose** and must not be "filled in": ASHRAE 62.1 defines ventilation rates, not a CO2 ppm limit (asserting one is the exact false claim `GUIDELINE_CITATIONS` rule 4 exists to prevent), and ASHRAE 55 defines thermal comfort through PMV rather than a fixed temperature. Both surface as `unrated` rather than being compared against something they do not define.

### Key invariants

- Endpoint handlers stay thin — all business logic lives in orchestration/executor modules.
- **A metric pack is never truncated below its own length.** The limit travels with the pack in `metric_planning`, and handlers only ever do `plan.selected` — they must not re-slice. This was previously a comment asking thirteen call sites to behave, and two of them didn't: a comfort comparison capped at 8 against a 10-metric pack silently dropped `sound` and `light`, the two metrics that make it a comfort assessment.
- **There is exactly one intent ladder.** `query_orchestrator.plan_branch` maps a `RoutePlan` to one `Branch`; `render_sync` and `render_stream` both consume that object and neither may branch on intent itself. Adding an executor means writing one branch factory — if you find yourself editing two ladders, the drift that lost the stream its citations is starting again.
- A `Branch` is either *instant* (`answer` set: a fixed confirmation or question, no model call) or *generated* (`run_sync`/`open_stream`). Blocking pre-work goes in `prepare` so the stream renderer can offload it and both renderers share its result.
- A streamed answer must carry the same citations as the sync one. The sync response returns `citation_sources` + `footnotes` in its body; the stream emits them in a terminal `sources` frame (`executors/sse.py::sources_event_for_answer`) resolved from the accumulated tokens. Any new streaming executor that grounds its answer in guideline records must emit that frame before `done`.
- Every streaming path terminates with `done`, even on failure — an executor that loses its LLM emits its deterministic fallback text first, and route-level failures go through `runtime_errors.stream_error_payload` (which emits `error` + `done`). A client must never be left waiting on a silent stream.
- `ConversationContext` is immutable (`frozen=True`) and built once per turn.
- Conversations are owned by the authenticated caller (`storage/conversation_store.py`). Anything that reads or writes turns passes the caller id through; reusing another caller's `conversation_id` raises `ConversationAccessError` → HTTP 403.

## Answer-quality benchmark

`tests/answer_eval.py` + `tests/answer_eval_kit/` score the **end-to-end answer**. The two
existing runners score decisions — `router_eval` the plan, `retrieval_eval` the cards — and
between them they cannot see the failure mode that motivated most of this file: an answer
produced from a correct plan over correct evidence that still says something the evidence
does not.

**The evidence envelope is the ground truth, and it is captured rather than written down.**
Expected values are deliberately absent from `answer_eval_cases.json`. A hand-copied "PM2.5
averaged 9.19" is wrong an hour later, and a case set full of stale numbers is a case set
nobody re-runs. Instead `answer_eval_kit/envelope.py` wraps the one function on each
executor path that assembles the model's context (`_build_db_context_data`,
`build_knowledge_grounding`, the two `_build_prompt`s) and keeps the exact string the model
was given. Every answer metric is then a comparison against that string, so the scorer
cannot disagree with the system about what the evidence was, and the case set stays valid
as the building changes.

**A benchmark over live data needs the clock frozen as well as the data.**
`answer_eval_kit/cassette.py` records every sensor/predictions `GET` at the HTTP layer —
the same seam `fake_sensor_api` uses, so `api_client`'s row conversion and merging still run
for real — and pins `time_windows.now()` to the recording instant. Freezing only the data
does not work: "today" resolves to a different window on every run, so the replayed requests
would ask for windows nobody recorded. A replay miss is a hard error, never a passthrough,
because a case that quietly reached the live API would be scored against data nobody has.

**Deterministic first; the judge gets only what has no test.** `scorers.py` decides
everything decidable by comparison — every number in the answer traced to the envelope,
citation markers resolved, metrics the assessment flagged actually named, UI parameters,
role contracts, sync/stream parity, abstention, access control. `judge.py` covers what is
genuinely model-shaped: claim-level entailment, whether the question asked was the question
answered, role fit. Two properties make the judged half auditable rather than decorative:
every SUPPORTED claim must quote the envelope **verbatim** and the quote is checked by string
search (`judge_quote_validity` is a measurement of the judge, obtained free), and the judge
is also asked about numbers the deterministic tracer already decides, so their agreement is
an external validity check requiring no human labels (`concordance` — the tracer wins).

**Claim-level binary, never a 1–5 scale.** Likert judges cluster and the resolution that
survives is largely answer length, which would penalise `occupant` and `executive` exactly
where their contract is being met. The faithfulness rubric is also blind to the role, so a
judge cannot excuse an unsupported claim as audience-appropriate; role is judged separately,
where it is the subject.

The scorecard aggregates Σnumerator/Σdenominator with a **case-clustered** bootstrap CI
(`stats.py`): a case contributes many correlated claims, and resampling observations rather
than cases would report intervals several times too narrow. `stats.py` also carries the
agreement statistics (κ and Gwet's AC1 — report both; κ collapses under the high prevalence a
working system produces), BH-FDR for reporting many metrics at once, and the ARES-style PPI
estimator for the day human labels exist.

Like the other two runners it is network-dependent by design and deliberately not
`test_`-prefixed. A bug in an answer belongs here as a case first.

## Routing Preference

**Prefer LLM-based routing over regex.** The clarify decision follows the same rule: the router sets `needs_clarification` + `clarification_question` (honored only when the request passes `allow_clarify`), rather than a keyword gate in the DB executor deciding when scope is "underspecified".

 Regex is a last resort (emergency fallback only). When improving or extending routing behavior, the right approach is to tune the system prompt in `llm_router_planner.py::_SYSTEM_PROMPT` and adjust intent definitions and examples — not to add regex patterns. The LLM handles ambiguity, typos, and natural language variation far better than keyword matching. Regex rules exist only in `_fallback_plan()` to cover the case where the Ollama endpoint is completely unreachable.

**Worked example — the definite-article bug, fixed by prompting alone.** *"what is CO2?"* asks for the concept; *"what is the CO2?"* asks for this building's reading. The router got this wrong in both directions: it read acronyms (VOC, IEQ, PM2.5) as glossary entries even behind an article, and it copied the previous turn's route whenever the same metric came up again, so *"what is humidity?"* after a humidity reading returned a value instead of a definition. Prose rules did not fix it — measured on a 68-call probe (both directions, with and without prior conversation): prose rules alone 55/68, a symmetric article rule 58/68, a single categorical `value|concept` field 56/68. What worked, at 68/68, was **changing the output order**: two scratchpad fields, `metric_phrase` (quote the metric wording, article included) and `metric_has_article` (does it start with "the"?), declared *before* `intent`, plus an explicit statement that prior turns never add or remove the article. Nothing parses those fields — forcing the decision to be made and written down before the intent is the entire mechanism, which is why `_parse_llm_response` carries a comment telling you not to delete them.

The transferable lesson: when the model is ignoring a rule, **making it emit the decision as a field usually beats restating the rule more forcefully** — and a stronger restatement can overshoot into the opposite error, which is what the eval catches and hand-sampling does not. Measure variants against `tests/router_eval.py`; a routing bug is fixed when the scorecard says so.

## Configuration

All runtime settings come from `.env` (auto-loaded by `core_settings.py`) and the process environment. Shell env vars win over `.env` values. Key variables:

| Variable | Purpose |
|---|---|
| `OLLAMA_ROUTER_MODEL` | LLM used for intent routing (default: `qwen3:30b-a3b-instruct-2507-q4_K_M`) |
| `OLLAMA_ROUTER_BASE_URL` | Ollama endpoint for the router |
| `OLLAMA_MODEL` / `OLLAMA_BASE_URL` | Separate model/endpoint for answer generation |
| `DATABASE_URL` | Postgres connection (or use `DB_*` components). Resolved lazily on first use — the process no longer fails at import when it is unset (only the guideline/knowledge-card path requires it) |
| `SENSOR_API_BASE_URL` | Base URL of the Smart CRG sensor REST API for latest readings / agg-summaries (default: `http://192.168.50.99:7001`) |
| `PREDICTIONS_API_BASE_URL` | Base URL of the forecast/predictions API (default: `https://api.smart-crg.com`) |
| `OLLAMA_ROUTER_NUM_PREDICT` | Token budget for the router's JSON plan (default: `768`). Too low truncates the plan and silently drops the route to the regex fallback |
| `MAX_QUERY_WINDOW_DAYS` | Upper bound on a resolved query window (default: `366`). Aggregation is always hourly, so this is what stops one question fanning out into tens of thousands of upstream buckets. When it trims a window the label says so, since the label reaches the answer LLM |
| `DISPLAY_UTC_OFFSET_HOURS` | UTC offset used for **both** parsing question dates and labelling timestamps (default: `4`, Gulf Standard Time). `time_windows.target_tz()` is the single source — never hardcode an offset |
| `RAG_API_KEYS` | Comma-separated API keys accepted on `/query`, `/query/stream`, `/sensors/latest/{space}`, `/ifc/summary` (send `X-API-Key: <key>` or `Authorization: Bearer <key>`). **Unset by default, which leaves those endpoints open** and puts every caller in one shared conversation namespace; set it before exposing the service beyond localhost. Each key maps to a distinct caller id that owns its conversations — reusing another caller's `conversation_id` returns 403 |
| `RAG_API_CORS_ALLOW_ORIGINS` / `RAG_API_CORS_ALLOW_CREDENTIALS` | CORS origins/credentials. Credentials are auto-disabled when origins are wildcarded (`*`), since browsers reject that combination — set explicit origins to use credentialed CORS |
| `EMBEDDING_MODEL_DIR` | Directory holding the locally materialised embedding weights (default: `./models`; the Docker image bakes them at `/opt/models`). `resolve_model_source` loads from here when present, so no request path pulls ~1.3 GB from the Hugging Face hub — which is what a uvicorn `--reload` restart or a recreated container used to do. Populate it for a non-Docker run with `python scripts/download_embedding_model.py`. Absent, it falls back to the hub id and downloads once per process |
| `IFC_MODEL_PATH` | Path to the IFC building model for `ifc_model_qa` (default: `./smart.ifc`) |
| `DOWNLOAD_SPACE_SLUG` | Default `{slug}` for the `download_data` endpoint path when no space is named (default: `smart_lab`) |
| `DOWNLOAD_DEFAULT_INTERVAL` | Default aggregation interval for `download_data` when none is named (default: `1h`, emitted to the frontend as `1hr`) |
| `SENSOR_STALE_HOURS` | Age threshold (hours) above which a sensor reading is flagged faulty/offline by `sensor_inspection` (default: `24`) |
| `DEFAULT_STAKEHOLDER_ROLE` | Role used when neither the request nor the conversation supplies one — `occupant` (default) \| `facility_manager` \| `researcher` \| `executive`. `occupant` reproduces the single persona the assistant had before roles existed. An unrecognised value falls back to it |

Two distinct Ollama models are configured separately: one for routing (`OLLAMA_ROUTER_*`) and one for answer generation (`OLLAMA_*`). Keep these separate — the router runs at temperature 0.0 with constrained output; the answer model has different latency/quality tradeoffs.

## Endpoints

These are all the routes the app serves:

- `POST /query` — routed query, single JSON response
- `POST /query/stream` — routed query as SSE (`status`, `meta`, `meta_update`, `token`, `sources`, `done`, `error`)
- `GET /` — service info
- `GET /health` — liveness check (unauthenticated, for probes)
- `GET /sensors/latest/{space}` — latest reading snapshot for a space
- `GET /ifc/summary` — parsed structured summary of the IFC building model (units, storeys, element counts, materials)
- `GET /roles` — stakeholder roles accepted by `/query`, with labels and the server default

Everything except `/` and `/health` requires an API key when `RAG_API_KEYS` is set.

## Debugging

There is no route-preview, SQL-proof, or KPI endpoint — inspect a routing decision from
`metadata` on a normal `/query` response (`intent`, `route_confidence`, `planner_model`,
`fallback_used`, `resolved_question`) or from the `meta` frame on the stream. Router
degradation is logged as a warning by `_log_router_fallback` when the LLM is unreachable.

For a routing *behaviour* question ("did my prompt change break follow-ups?"), use
`python tests/router_eval.py` rather than sampling questions by hand — it reports a
per-capability scorecard and shouts when a case fell through to the regex fallback, which
is otherwise invisible except as `fallback_used` in the metadata.
