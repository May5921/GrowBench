# Superseded

The self-built harness in this directory (custom A-F task suite in
`tasks.py`, `run_contestant.py`, `aggregate.py`, `list_contestants.py`,
plus `contestants.json` and the old weights in `config.json`) is
**superseded** by the MemEval + LoCoMo scheme in `adapters/` and is kept
only as history. Do not use it for new results; its self-made questions
have no external benchmark to compare against.

Still in use by the new scheme: `proxy.py` (the isolated model proxy)
and `config.py` (reads `model` / `upstream_base_url` from `config.json`).
