# Dynamic-behavior audit

Date: 2026-12-16
Scope: extraction, relationship integrity, identity resolution, deduplication,
typed-memory validation, and secondary graph projection.

## Changes made in this audit

- Removed the two post-extraction sentence handlers that rewrote first-person
  resource-use clauses and resolved one specific workplace-context sentence.
  The extractor output now flows into the general relationship-discovery and
  evidence-verification pipeline without those special rewrites.
- Replaced example-specific extraction instructions with open-vocabulary
  relationship guidance. Predicates are selected from source meaning rather
  than a fixed list; contextual links and dependencies are treated separately.
- In production mode, where the dynamic relationship discoverer is configured,
  the integrity engine no longer runs its legacy predicate-specific regex
  repair catalogue. The discoverer proposes source-grounded edges and JEV
  verifies them before persistence. The regex catalogue remains only as an
  offline fallback when no discoverer is configured.
- Removed the fixed event-noun list used to generate episodic identity anchors.
  Event identity now uses an extractor-provided canonical `metadata.event_name`
  (or an explicit typed event label/context) rather than requiring the event to
  match a predefined noun such as meeting, release, or conference.
- Removed the fixed multi-valued predicate whitelist. A changed value for an
  unfamiliar predicate is treated as potentially conflicting and escalated to
  JEV rather than being automatically assumed to coexist.
- Removed the fixed task-action verb whitelist. Task validation no longer
  warns merely because the user described a goal with a verb outside a
  predefined list.
- Generalized polarity comparison around the canonical `NOT_` prefix and
  retained normalization for legacy negative predicate spellings.

## Intentionally fixed contracts (not sentence-specific behavior)

- The six memory types and their typed detail fields are application schema
  contracts. Making them arbitrary would require a schema and migration redesign,
  not simply deleting conditionals.
- Required fields, ordered procedure steps, event identity/provenance,
  user/speaker scoping, operation states, and database synchronization
  invariants remain deterministic.
- The known single-value predicate set is still a conservative optimization
  for familiar identity fields. Predicates outside that set are not assumed to
  be single- or multi-valued; they are escalated for semantic resolution.
- Relationship alias normalization retains a small compatibility map for
  legacy records. Unrecognized predicates pass through as normalized
  UPPER_SNAKE_CASE values rather than being rejected.
- Temporal parsing and entity-type inference still contain deterministic
  fallbacks. The extractor's structured timespan and entity types remain the
  primary source; the fallback parsers are not a universal language
  understanding system.

## Remaining limitations to address in later passes

1. Dynamic relationship discovery currently uses the entity list produced by
   extraction. If extraction omits an entity entirely, discovery cannot safely
   invent that endpoint. A separate source-grounded entity-completion stage
   would be needed before relationship discovery.
2. The deterministic temporal parser recognizes a bounded set of English date
   and relative-time forms. Structured model extraction should remain primary,
   and broader multilingual temporal parsing needs dedicated tests.
3. The known single-value predicate hints and legacy predicate aliases are
   still explicit catalogues. They are fallback/compatibility aids, not the
   complete relationship ontology. New predicates must continue to route
   through semantic evaluation.
4. Typed episodic/procedural merge logic is necessarily aware of the current
   schema fields. Adding a new memory type requires updating schema,
   validation, identity, merge, and graph projection together.

## Verification status

The changes are committed to
`implementation/integrity-batch-identity`. The GitHub connector did not
report CI status checks for these commits, and no local Python runtime was
available here. Run the focused and full pytest commands in the repository
before treating this audit batch as verified.
