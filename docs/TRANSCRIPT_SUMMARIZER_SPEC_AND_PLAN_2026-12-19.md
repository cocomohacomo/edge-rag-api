# Transcript Summarizer: Product Specification and Implementation Plan

- Status: Proposed specification
- Date: 2026-12-19
- Product direction: transcript summarization, not generative RAG
- Primary constraint: approximately 200 MiB maximum process memory
- Runtime target: Windows 11, offline, CPU-only, Python 3.10+
- Output: narrative summary and structured summary, both derived from the same evidence-bound intermediate representation

## 1. Product definition

This repository is being redirected from a general-purpose RAG answer-generation prototype to an ultra-lightweight engine for summarizing ASR transcripts.

The engine accepts transcription text and, when available, segment metadata (speaker, start/end timestamps, segment ID, confidence). It produces two synchronized views:

1. **Narrative summary**: concise Japanese prose describing the overall discussion, topic progression, important reasoning, agreements, disagreements, and unresolved points.
2. **Structured summary**: topic groups, decisions, action items, owners, deadlines, conditions, questions, unresolved items, risks, and speaker-attributed positions.

Both views MUST be generated from one shared evidence/claim ledger. They must not be generated independently because independent generation can create contradictions.

The default engine MUST work without an LLM, embedding model, network connection, GPU, or model download. An optional model integration is out of scope for the initial product and must never be required for correctness or startup.

## 2. Non-goals

- General document question answering and free-form chat.
- Open-ended reasoning beyond what the transcript supports.
- Inventing missing owners, deadlines, decisions, causal links, or consensus.
- Treating ASR confidence as proof that a statement is true.
- Aggressive removal of repeated speech: repetition may express emphasis, correction, disagreement, or a changed decision.
- Replacing the source transcript or modifying its original timestamps.
- Requiring a neural language model, vector database, or external service.

## 3. Input contract

Canonical input is a sequence of transcript segments. Plain text is supported by converting it into segments with unknown speaker and no timestamps.

Suggested data contract:

```json
{
  "transcript_id": "meeting-001",
  "language": "ja",
  "segments": [
    {
      "segment_id": "s001",
      "speaker_id": "speaker-1",
      "start_ms": 1200,
      "end_ms": 4300,
      "text": "来月から新しいシステムを使いたいと思います。",
      "confidence": 0.94
    }
  ]
}
```

Validation rules:
- Segment order is preserved; timestamps are optional but, when present, must be non-negative and end >= start.
- Original text and segment IDs are immutable in the processing pipeline.
- Missing speaker IDs are represented as unknown, never guessed.
- Confidence is optional metadata only. It may prioritize review but must not silently delete content.
- Large inputs are processed incrementally; the implementation must not require a second full copy of the transcript.

## 4. Output contract

Return a versioned object containing:

- `narrative_summary`: Japanese prose, with each sentence linked to one or more evidence IDs.
- `structured_summary`:
  - `topics[]`: topic label, short description, time range, evidence IDs.
  - `decisions[]`: decision/status, exact decision content, conditions, evidence IDs.
  - `action_items[]`: task, owner (nullable), deadline (nullable), status, evidence IDs.
  - `speaker_positions[]`: speaker, position/opinion, supporting evidence IDs.
  - `unresolved_items[]`: open question, missing information, evidence IDs.
  - `risks_and_conditions[]`: condition, exception, risk, evidence IDs.
- `coverage`: counts of source segments and represented evidence.
- `warnings[]`: conflicts, unknown speaker, missing owner/deadline, ambiguous ASR text, or unsupported relation.
- `provenance`: source segment IDs and timestamp ranges for every claim.

Every factual claim in either output MUST be traceable to source segment(s). Nullable means unknown, not inferred.

## 5. Processing architecture

### Stage A: Transcript normalization
- Normalize line endings and whitespace without rewriting source text.
- Detect punctuation/sentence boundaries where absent.
- Detect likely fillers and disfluencies as annotations.
- Detect exact/near-exact duplicate ASR segments.
- Preserve corrections, contrastive repetition, emphasis, negation, and self-repair.
- Keep a mapping from normalized spans back to original segment IDs and offsets.

Normalization is non-destructive. The raw transcript remains available for citations and review.

### Stage B: Utterance and claim extraction
Use deterministic, low-memory rules initially:
- classify utterances as question, answer, proposal, opinion, reason, agreement, disagreement, decision, task, status, condition, correction, or other;
- extract explicit subjects, actions, objects, polarity, conditions, quantities, units, dates, deadlines, and named speakers when directly stated;
- identify speech acts such as "決定", "提案", "検討", "保留", "できない", "不要";
- attach exact source segment IDs and character offsets to every extracted item.

Rules must be conservative. Uncertain classifications remain unknown/other rather than being forced into a category.

### Stage C: Topic segmentation and conversation relations
- Split topics using lexical continuity, discourse markers, speaker turns, and temporal gaps.
- Build a compact graph of explicit relations: responds_to, supports, opposes, corrects, refines, decides, assigns, and conditional_on.
- Only create an edge when a rule has explicit evidence; do not infer causality or agreement from adjacency alone.
- Allow a topic to recur later and link it to the earlier topic.

### Stage D: Evidence and information ledger
Each claim stores:
- claim ID and type;
- normalized value and original quote;
- speaker ID if known;
- timestamp range if known;
- source segment IDs and offsets;
- polarity and condition scope;
- quantity/unit/deadline values;
- confidence/ambiguity flags;
- status: supported, disputed, insufficient, or superseded.

Conflict resolution must be explicit:
- repeated identical claims may be merged while retaining all evidence;
- explicit correction or later decision can supersede earlier content, with both retained in history;
- unresolved disagreement remains disputed;
- a later timestamp alone does not automatically make a statement authoritative;
- "proposal", "consideration", and "decision" are distinct statuses.

### Stage E: Dual summary composition
Both outputs are rendered from the same validated ledger.

Narrative summary:
- prioritize topic, conclusion/decision, rationale, conditions, and unresolved points;
- use extracted source sentences where possible;
- use deterministic Japanese templates for connecting claims;
- do not paraphrase in a way that strengthens certainty or changes polarity;
- label uncertainty and disagreement explicitly.

Structured summary:
- expose topics, decisions, action items, owners, deadlines, speaker positions, unresolved items, and conditions;
- never fill unknown owner/deadline fields by guessing;
- retain evidence IDs and timestamp links.

### Stage F: Independent validation
Before returning results, validate:
- every summary sentence/field has evidence;
- no unsupported name, number, date, deadline, owner, or commitment was added;
- polarity and negation are preserved;
- conditions and exceptions remain attached to the correct claim;
- proposal is not upgraded to decision;
- disagreement is not flattened into consensus;
- superseded and current decisions are distinguished;
- all cited segment IDs exist;
- narrative and structured outputs do not contradict each other.

If validation fails, remove or downgrade only the failing claim and emit a warning. Do not use an LLM retry loop.

## 6. Memory and performance requirements

The 200 MiB target is a process-level budget, not a claim about total OS memory. Benchmark and report at least:
- peak RSS / working set;
- private bytes where available on Windows;
- Python allocation peak as a supplementary metric;
- cold start and warm processing time;
- throughput in input characters and segments per second.

Initial budget proposal (to be validated, not assumed):
- application/runtime baseline: 45 MiB;
- normalization and segmentation: 25 MiB;
- ledger and topic graph: 35 MiB;
- composition and validation: 25 MiB;
- bounded working buffers/cache: 20 MiB;
- safety headroom: 50 MiB.

Implementation requirements:
- process input in bounded batches;
- avoid retaining duplicate full-text copies;
- use compact dataclasses/slots or equivalent compact records where beneficial;
- avoid heavyweight NLP frameworks and large dictionaries;
- bound caches and graph growth;
- use SQLite only for optional persistence/indexing, not as a requirement for in-memory summarization;
- benchmark worst-case long transcripts, not only short fixtures.

Hard acceptance gate: peak process memory <= 200 MiB for the defined benchmark workload. The workload (transcript length, segment count, speakers, and topic count) must be documented before claiming compliance.

## 7. Quality metrics and initial acceptance targets

Build a manually reviewed Japanese transcript Gold set covering meetings, interviews, lectures, multi-speaker discussions, noisy ASR, long recordings, and correction-heavy dialogue.

Measure:
- decision precision/recall;
- action-item precision/recall;
- owner and deadline exact-match accuracy;
- topic segmentation quality;
- speaker attribution accuracy;
- polarity/condition/quantity preservation;
- unsupported-claim rate;
- evidence traceability;
- narrative coverage and redundancy;
- compression ratio;
- processing latency and peak memory.

Initial gates for release candidates:
- unsupported factual claims: 0 in the deterministic test corpus;
- provenance validity: 100%;
- polarity/negation preservation: 100% on targeted tests;
- numeric/date/deadline exactness: 100% on targeted tests;
- decision/action-item precision: >= 95% on Gold;
- owner/deadline values: exact match or null/unknown, never guessed;
- memory: <= 200 MiB on the published benchmark workload.

Targets are evaluation gates, not current measured results. Report precision and recall separately; do not hide omissions behind high precision.

## 8. Compatibility and migration

- Keep the existing offline SQLite FTS5 Japanese bigram retrieval as an optional transcript search/index feature, not as the central summarization pipeline.
- Reuse useful primitives from `evidence_ledger.py`, `attribute_validation.py`, `semantic_constraints.py`, and carefully selected parts of `morphological_generation.py` after code review.
- Do not carry forward prompt construction, LLM continuation, model-specific workflows, or generation retry as required runtime paths.
- Keep the old RAG answer path isolated during migration. Remove it only after replacement tests and compatibility review.
- Rename product-facing descriptions and CLI help from RAG/chat to transcript summarization when the new CLI is ready. Repository name may remain unchanged for now.
- Preserve offline guarantees and existing supported document utilities only if they do not increase the default memory footprint or distract from the transcript-first product.

## 9. Proposed module layout

- `rag/transcript_schema.py`: input/output data contracts.
- `rag/transcript_normalizer.py`: non-destructive normalization and offset mapping.
- `rag/utterance_analyzer.py`: speech-act and claim extraction.
- `rag/topic_segmenter.py`: topic segmentation and explicit relation graph.
- `rag/transcript_ledger.py`: evidence-bound claim ledger and conflict/supersession handling.
- `rag/summary_composer.py`: narrative and structured rendering from one ledger.
- `rag/summary_validator.py`: independent consistency and provenance checks.
- `rag/transcript_pipeline.py`: streaming orchestration and diagnostics.
- `benchmarks/transcript_gold/`: anonymized/manual Gold fixtures and annotations.
- `benchmarks/benchmark_transcript_summary.py`: repeatable time and memory benchmark.

The existing `rag/core.py` storage/search functionality should remain separate from the transcript summarization core.

## 10. Implementation plan and gates

### Phase 0: Baseline and design lock
- Record current main SHA, test baseline, dependency footprint, and memory baseline.
- Inspect all current modules and identify reusable code versus generation-only code.
- Define transcript JSON schema and benchmark workload.
- Deliver: architecture decision record and baseline report.

### Phase 1: Data model and provenance
- Implement transcript input/output schema.
- Add stable segment IDs, timestamp handling, speaker handling, and offset mapping.
- Add tests for missing metadata, malformed timestamps, Unicode offsets, and long input.
- Gate: all output claims must be representable with provenance.

### Phase 2: Non-destructive normalization and utterance analysis
- Implement filler/disfluency annotations, duplicate detection, sentence splitting, speech-act labels, and conservative attribute extraction.
- Add tests for negation, self-correction, repetition, contrast, questions, and uncertain ASR.
- Gate: normalization never destroys source content or changes polarity.

### Phase 3: Topic segmentation and ledger
- Implement topic grouping, explicit discourse relations, evidence binding, conflict and supersession states.
- Add multi-speaker and long-gap tests.
- Gate: disagreement and proposal/decision distinctions survive.

### Phase 4: Dual summary composer
- Render narrative and structured outputs from the same ledger.
- Add deterministic Japanese templates and source-linked sentences.
- Gate: both output forms carry consistent facts and provenance.

### Phase 5: Independent validator and Gold evaluation
- Add claim-level, polarity, condition, quantity, deadline, speaker, and cross-output validation.
- Build reviewed Gold corpus and report precision/recall/coverage.
- Gate: meet quality targets or document specific blockers; no release based on unit tests alone.

### Phase 6: Memory/throughput optimization
- Profile cold/warm runs and worst-case transcripts.
- Optimize object count, buffering, regex passes, SQLite access, and repeated tokenization.
- Gate: <= 200 MiB peak process memory and published throughput figures.

### Phase 7: Product and CLI migration
- Add `summarize` CLI/API, JSON output, human-readable output, and timestamp/source navigation.
- Update README, setup scripts, examples, and package docs.
- Keep legacy RAG path behind a compatibility boundary until removal is safe.
- Gate: clean offline install and end-to-end transcript workflow on Windows 11.

## 11. First benchmark workload

The first reproducible workload must include:
- short: 5 minutes, 2 speakers;
- medium: 60 minutes, 6 speakers;
- long: 180 minutes, 12 speakers;
- correction-heavy dialogue;
- frequent negation and conditional statements;
- multiple decisions and action items;
- repeated topics and unresolved disagreement;
- ASR punctuation errors and missing speaker/timestamp metadata.

Publish transcript character count, segment count, speaker count, topic count, runtime, peak memory, and all quality metrics for each fixture.

## 12. Definition of done

The product is ready for a release candidate only when:
1. Both narrative and structured summaries are produced from the same evidence-bound ledger.
2. Every factual claim has source segment/timestamp provenance where available.
3. Negation, conditions, numbers, deadlines, speaker attribution, and disagreement are preserved.
4. The Gold evaluation demonstrates useful decision/action-item extraction and acceptable narrative coverage.
5. The published worst-case benchmark stays within 200 MiB peak process memory.
6. The default workflow is fully offline and requires no model files.
7. README and CLI accurately describe a transcript summarizer, not an LLM-powered answer generator.
