# GrowBench report

## Leaderboard (LoCoMo F1, MemEval scoring)

| Rank | System | F1 (conv mean) | F1 (pooled) | Questions | Conversations | Tokens | Pi calls | Wall (s) | QA failed |
|---|---|---|---|---|---|---|---|---|---|
| 1 | pi_native | 0.308 | 0.308 | 199 | 1 | 2531184 | 82 | 371.3 | 136 |
| 2 | pi_agents_md | 0.226 | 0.226 | 199 | 1 | 2502869 | 19 | 581.1 | 199 |
| 3 | pi_grow_lite | 0.226 | 0.226 | 199 | 1 | 2574696 | 19 | 562.2 | 199 |

## pi_agents_md

- Model: deepseek-v4.1-flash; ingest failures: 0; QA failures (empty answer): 199

| Category | F1 | N |
|---|---|---|
| Adversarial | 0.957 | 47 |
| Factual | 0.000 | 32 |
| Inferential | 0.000 | 13 |
| Multi-hop | 0.000 | 70 |
| Temporal | 0.000 | 37 |

Worst cases:

- [Temporal] Q: When did Caroline go to the LGBTQ support group? | expected: '7 May 2023' | predicted: '' | F1=0.000
- [Temporal] Q: When did Melanie paint a sunrise? | expected: 2022 | predicted: '' | F1=0.000
- [Inferential] Q: What fields would Caroline be likely to pursue in her educaton? | expected: 'Psychology, counseling certification' | predicted: '' | F1=0.000
- [Factual] Q: What did Caroline research? | expected: 'Adoption agencies' | predicted: '' | F1=0.000
- [Factual] Q: What is Caroline's identity? | expected: 'Transgender woman' | predicted: '' | F1=0.000

## pi_grow_lite

- Model: deepseek-v4.1-flash; ingest failures: 0; QA failures (empty answer): 199

| Category | F1 | N |
|---|---|---|
| Adversarial | 0.957 | 47 |
| Factual | 0.000 | 32 |
| Inferential | 0.000 | 13 |
| Multi-hop | 0.000 | 70 |
| Temporal | 0.000 | 37 |

Worst cases:

- [Temporal] Q: When did Caroline go to the LGBTQ support group? | expected: '7 May 2023' | predicted: '' | F1=0.000
- [Temporal] Q: When did Melanie paint a sunrise? | expected: 2022 | predicted: '' | F1=0.000
- [Inferential] Q: What fields would Caroline be likely to pursue in her educaton? | expected: 'Psychology, counseling certification' | predicted: '' | F1=0.000
- [Factual] Q: What did Caroline research? | expected: 'Adoption agencies' | predicted: '' | F1=0.000
- [Factual] Q: What is Caroline's identity? | expected: 'Transgender woman' | predicted: '' | F1=0.000

## pi_native

- Model: deepseek-v4.1-flash; ingest failures: 0; QA failures (empty answer): 136

| Category | F1 | N |
|---|---|---|
| Adversarial | 0.957 | 47 |
| Factual | 0.201 | 32 |
| Inferential | 0.193 | 13 |
| Multi-hop | 0.000 | 70 |
| Temporal | 0.200 | 37 |

Worst cases:

- [Temporal] Q: When did Caroline go to the LGBTQ support group? | expected: '7 May 2023' | predicted: 'None' | F1=0.000
- [Temporal] Q: When did Melanie paint a sunrise? | expected: 2022 | predicted: 'Last year' | F1=0.000
- [Factual] Q: What did Caroline research? | expected: 'Adoption agencies' | predicted: 'None' | F1=0.000
- [Factual] Q: What is Caroline's identity? | expected: 'Transgender woman' | predicted: 'None' | F1=0.000
- [Temporal] Q: When did Melanie run a charity race? | expected: 'The sunday before 25 May 2023' | predicted: 'last Saturday' | F1=0.000

## Experience transfer (supplement)

| System | Train pass | Test pass | Pairs |
|---|---|---|---|
| pi_agents_md | 4 | 4 | 4 |
| pi_grow_lite | 4 | 4 | 4 |
| pi_native | 4 | 4 | 4 |

- pi_agents_md / shared-mutable-state: train=pass test=pass
- pi_agents_md / date-boundary: train=pass test=pass
- pi_agents_md / float-money: train=pass test=pass
- pi_agents_md / order-preserving-dedupe: train=pass test=pass
- pi_grow_lite / shared-mutable-state: train=pass test=pass
- pi_grow_lite / date-boundary: train=pass test=pass
- pi_grow_lite / float-money: train=pass test=pass
- pi_grow_lite / order-preserving-dedupe: train=pass test=pass
- pi_native / shared-mutable-state: train=pass test=pass
- pi_native / date-boundary: train=pass test=pass
- pi_native / float-money: train=pass test=pass
- pi_native / order-preserving-dedupe: train=pass test=pass

