"""Tools — RunContext[HarnessDeps] signature.

The 6 registered tools (`agents.TOOLS`) — each kind of source is found first, then read by the id found:
  sentencing_search       (a charge name or a statute → official charge names with their ids, and their articles)
  sentencing_read         (the charges' ids → rules, penalties, guideline, factors, articles, actual sentences)
  statute_search          (deterministic SQL; finds statutes, administrative rules and tax treaties)
  statute_read            (deterministic SQL; the articles of the statute an id names)
  precedent_search        (trigram + morpheme FTS; optional Jev issue reordering)
  precedent_dive          (the sub-agent extracts and summarizes the body of a selected public judgment)

What `sentencing_read` reads, one module per source — not registered, data in and sections out:
  statutory_penalty    (charge_legal_map, clm_versions: each provision of a charge with its statutory penalty)
  sentencing_guideline (sg_*: a guideline category's types, recommended ranges and factors)
  sentence_statistics  (prec_*: first-instance sentences of the judgments holding the given charges)
"""
