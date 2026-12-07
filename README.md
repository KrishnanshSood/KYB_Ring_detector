# kyb-ring-detector

Know-your-business (KYB) checks look at one company at a time: is it registered, is the director real, does the address exist. A company built to pass those checks will pass them. This project checks something a single filing cannot fake on its own: how a company sits among the other companies registered in the same days. Instead of trusting each record, it verifies the records against each other.

On 8,164 real UK companies registered on 24 to 26 November 2026, days never used to build or tune it, the detector put 8 groups (152 companies) up for review. Read by hand, 5 were one person, or two people with the same surname, setting up 10 to 46 companies within 3 days with no earlier appointments; 2 were ordinary property groups; 1 needs a closer look. On synthetic pools with 120 planted rings it finds 92 to 98 of them at 0.88 to 0.99 precision.

It reads a pool of newly incorporated UK companies (synthetic, or the public Companies House register), proposes groups that are linked by a person or an address, and scores each group on seven signals. Every point of the score comes with the evidence behind it, so a reviewer can check it against the register. No model is trained and no LLM is used: the same input always gives the same output.

## Results on synthetic data

The detector was scored on 6 pools per preset generated from seeds 901 to 906, with 20 planted rings per pool (120 rings per preset). A cluster is flagged at score 2.5.

| preset | pool | rings found | precision | recall | F1 | per-seed F1 | flagged in a pool with no rings |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| default | 10,000 companies over 30 days | 92/120 | 0.99 | 0.77 | 0.86 | 0.82 to 0.92 | 1 |
| realistic | 10,000 companies over 4 days | 98/120 | 0.88 | 0.82 | 0.84 | 0.72 to 0.92 | 3 |

Per-seed ranges: default precision 0.94 to 1.00, recall 0.70 to 0.85; realistic precision 0.74 to 1.00, recall 0.70 to 0.85. `realistic` packs the companies into 4 days, close to real UK daily volume, so same-day bursts and themed names happen by chance far more often.

These are the numbers after the real-data changes described below. The same seeds scored with the detector before those changes:

| | default before | default after | realistic before | realistic after |
| --- | ---: | ---: | ---: | ---: |
| rings found | 98/120 | 92/120 | 103/120 | 98/120 |
| precision | 0.91 | 0.99 | 0.92 | 0.88 |
| recall | 0.82 | 0.77 | 0.86 | 0.82 |
| F1 | 0.86 | 0.86 | 0.89 | 0.84 |
| easy rings | 42/42 | 42/42 | 42/42 | 41/42 |
| medium rings | 42/42 | 41/42 | 42/42 | 41/42 |
| **hard rings** | **14/36** | **9/36** | **19/36** | **16/36** |
| false positives | 10 | 1 | 9 | 14 |

**Hard-ring recall dropped**, from 14 to 9 of 36 (default) and from 19 to 16 (realistic). The lost hard rings are mostly rings whose only planted features are a shared address and a shared corporate owner: the link cap holds them below review, and corporate ownership is not scored yet (see next steps), and rings whose burst has no shared person behind it (the burst now comes from a person's appointment history). In `realistic`, false positives rose from 9 to 14, 11 of them synthetic serial directors who, squeezed into 4 days, reach 9 to 11 appointments in 3 days: the new burst counts that as it would on the real register.

![Recall by difficulty](reports/figures/recall_by_difficulty.png)

What each signal is worth: the change in F1 when one component is switched off.

| switched off | default | realistic |
| --- | ---: | ---: |
| incorporation burst | -0.01 | -0.09 |
| shared officers | -0.05 | -0.07 |
| name theme | -0.06 | -0.06 |
| birth pattern | -0.05 | -0.04 |
| shared address | -0.02 | -0.01 |
| SIC homogeneity | 0.00 | -0.01 |
| legitimate-group discount | 0.00 | 0.00 |
| theme-block candidates | 0.00 | +0.01 |

![Ablation](reports/figures/ablation.png)

The legitimate-group discount no longer changes synthetic F1: the planted legitimate groups are linked by one person and one address, and the link cap already keeps them below review. It still matters on real data (below).

The full report, with the precision and recall curve, every false positive and every missed ring, is in [reports/synthetic_eval.md](reports/synthetic_eval.md).

**What these numbers do and do not say.** The generator and the detector were written by the same author, so the planted rings test the signals they were designed around. Seeds 901 to 906 have now been scored twice (before and after the changes); no setting was chosen on them. The numbers show the pipeline works as intended on that data. They are not an estimate of precision on the real register.

## How it works

```mermaid
flowchart LR
    A[Pool of new companies<br/>synthetic or Companies House] --> B[Normalise names and addresses<br/>resolve officers into people]
    B --> C[Candidate groups<br/>shared person, shared address,<br/>same-theme names in a few days]
    C --> D[Appointment histories<br/>of the officers who link each group]
    D --> E[Score 7 signals<br/>each with evidence]
    E --> F[Select, join linked pieces,<br/>trim unlinked members]
    F --> G[Clusters at score 2.5 or more]
```

| signal | weight | what it measures |
| --- | ---: | --- |
| shared officers | 2.0 | one person or corporate owner on most of the group |
| shared address | 1.5 | the same registered office, ignoring high-volume formation agent addresses |
| (link cap) | 1.8 | shared officers and shared address together count at most 1.8, below the 2.5 threshold |
| incorporation burst | 1.0 | a linking officer appointed to more than 5 companies within 3 days (full score at 10), counted from their full appointment history |
| name theme | 1.5 | names drawn from one theme (gems, rivers, planets...) far above its base rate in the pool; generic words like HOLDINGS count a quarter |
| birth pattern | 1.5 | directors born in the same month or consecutive months or years |
| SIC homogeneity | 0.3 | identical, often generic, activity codes |
| legitimate group | -3.0 | names share a brand word that matches a director's surname, a UK-registered parent, or an older company with filed accounts under the same person; lowers the score, never clears it |

Officers are resolved into people across spellings ("SMITH, John A" and "John Smith") using name, birth month and year, and shared addresses, with a shared corporate owner as corroboration.

Two design choices carry most of the weight on real data:

- **Being connected is not suspicious.** One person and one address on several companies is what every small business with a holding company looks like. Shared officers and shared address show that companies are connected, so together they are capped at 1.8, and a group needs at least 0.7 from a burst, a name theme or a birth pattern to reach review. Identical SIC codes (at most 0.3) and a generic name template (at most 0.375) are not enough on their own, even together.
- **A burst is judged against the person, not the pool.** The burst counts a linking officer's appointments from their full Companies House appointment history, so the result is the same whether the pool covers one day or thirty, and appointments to companies outside the pool count too. Founding a holding company and two trading companies on one day scores 0.

### Worked example (synthetic)

An easy ring of 10 companies, score 5.81. The names in this example are generated.

| signal | contribution | evidence |
| --- | ---: | --- |
| birth pattern | +1.36 | 10 of 11 people born in consecutive months of one year |
| name theme | +1.35 | 9 of 10 names use landmark words (ACROPOLIS, ALHAMBRA, EIFFEL, EVEREST...), pool base rate 1.0%, lift 87x |
| shared officers | +1.03 | one director and one corporate owner on 10 of 10 companies |
| incorporation burst | +1.00 | that director was appointed to 10 companies in 3 days (14 appointments in their history) |
| shared address | +0.77 | 10 of 10 share one registered office |
| SIC homogeneity | +0.30 | 10 of 10 share the generic code 74909 |

Shared officers and shared address would add 3.50; capped, they add 1.80. The other four signals carry the ring past the threshold.

## Real data: Companies House

On real data the output is a list of clusters **for review**. A cluster means a group of companies shares structure; it is not a finding of wrongdoing. No company or person is named below. Real data is fetched from the public Companies House API (private limited companies only) and never leaves the machine: raw and processed data are gitignored.

### What the first run found, and what was changed

1 December 2026 was used to design the first real-data fixes. 2 to 4 December was then fetched as a held-out sample and run once. As found:

| | 1 December | 2 to 4 December (run once as held out) |
| --- | ---: | ---: |
| companies | 2,476 | 7,190 |
| linked groups (shared person or address, 3+ companies) | 41 | 123 |
| clusters for review | 5 | 42 |
| companies in those clusters | 23 (0.93% of the pool) | 196 (2.73% of the pool) |
| clusters where shared officer and shared address both fired | 5 | 42 |
| clusters that reached review without the burst | 5 | 37 |

**Most of those clusters were ordinary structures**: a person setting up a holding company and trading companies, property companies under one owner, numbered companies for separate sites, one brand split across several companies. One person and one registered office on three companies already scored 3.5, above the threshold, with nothing else. The held-out run exposed that weakness, so 2 to 4 December then became design data too, and the three changes above (the link cap, the burst from appointment histories, the older brand company) were designed on 1 to 4 December. The burst thresholds come from the same days: of 96 officers linking a candidate group, 3 in 4 had at most 5 appointments in their busiest 3-day window and 9 in 10 at most 9.

On the design days, with the final settings (in-sample, so not a test):

| | 1 December | 2 to 4 December |
| --- | ---: | ---: |
| clusters for review | 0 | 2 |
| companies in those clusters | 0 | 45 (0.63% of the pool) |
| scoring 2.0 to 2.5, just below review | 4 | 7 |

The 2 remaining clusters are one person each, each appointed to 10 or more companies within 3 days with no earlier appointments, at one registered office.

### Fresh held-out sample: 24 to 26 November 2026

These days were never used before. They were fetched, with the officer histories, after the settings were final and run once; nothing was changed after seeing the result.

| | 24 to 26 November |
| --- | ---: |
| companies | 8,164 |
| officer and PSC records | 19,756 |
| linked groups (shared person or address, 3+ companies) | 145 |
| clusters for review | 8 |
| companies in those clusters | 152 (1.86% of the pool) |
| scoring 2.0 to 2.5, just below review | 9 |
| shared officer and shared address fired | 8 of 8 |
| SIC homogeneity fired | 8 of 8 |
| incorporation burst fired | 7 of 8 |
| birth pattern fired | 1 of 8 |
| name theme fired | 1 of 8 (a generic template, +0.10) |
| legitimate-group discount fired | 0 of 8 (9 of 153 scored groups) |

Reading the 8 by hand (the author's reading, not a labelled result):

- 2 are ordinary property structures: 8 and 12 numbered property companies set up in one go under the director's own holding company. The legitimate-group discount missed both, because the companies' brand word is an abbreviation of the parent's name.
- 5 are one person, or two people with the same surname, appointed to 10 to 46 companies within 3 days with no earlier appointments, mostly with the dormant activity code 99999 and unrelated or invented-sounding names.
- 1 is a small retail group whose directors' birth dates are close together.

So on the fresh days, ordinary structures were a minority (2 of 8). Most clusters for review were mass incorporations by one person, which is exactly what the burst from the appointment history is meant to surface. Whether any of them is anything other than a formation business, a reviewer has to check.

Any real-data report that is committed has names replaced by salted hashes and addresses cut to the postcode district (`src/ringdetect/report/redact.py`).

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ringdetect synth --preset realistic      # a 10,000-company pool with planted rings
uv run ringdetect detect --preset realistic --top 5
```

Other commands:

```bash
uv run ringdetect eval --preset realistic       # precision and recall on the evaluation seeds
uv run ringdetect report                        # rebuild reports/synthetic_eval.md and figures
uv run pytest
```

Real data needs a free Companies House API key in `.env` (see `.env.example`). Each fetch prints the number of requests and the time it will take before it starts; responses are cached under `data/raw/` and the client stays under the 600 requests per 5 minutes limit.

```bash
uv run ringdetect fetch --from 2026-12-01 --to 2026-12-01 --yes
uv run ringdetect fetch-history --pool 2026-12-01_2026-12-01 --yes   # linking officers only
uv run ringdetect detect --source real --pool 2026-12-01_2026-12-01 --top 10
```

## Limitations

- Hard rings are found 9 of 36 (default) and 16 of 36 (realistic) times. Corporate ownership is not scored yet beyond counting a corporate owner as a link, so a ring linked only by an address and a corporate owner stays below review, as does a ring whose members share a date but no person.
- The burst needs a person who links the group. Corporate owners and PSC-only individuals have no appointment history on the register, so their burst is counted from the pool alone, and the evidence says so.
- Groups of companies with invented-sounding names under one person and one address, with nothing else, stay below review: no signal measures how a name was made.
- In the realistic synthetic preset, benign serial directors squeezed into 4 days look like bursts; 11 of the 14 false positives are of this kind.
- Companies House gives month and year of birth only, and no residential addresses; resolution of common names is weaker than on synthetic data.
- No real cluster has been confirmed or cleared by an outside source, so there is no real-data precision figure.

## Next steps

- An ownership-chain signal: a corporate owner registered outside the UK, or an ownership chain that never reaches a person. To be tested on a fresh real window.
- Officer resolution on real records: precision and recall from 100 hand-labelled pairs of real officer records, weighted by stratum size (1,552 confident merges, 97 borderline merges, 139 near misses), with 95% intervals. The synthetic resolution score is not reported as a result, because the generator and the resolver share assumptions.
- Score a longer fresh real window (weeks rather than days) with the same settings.
- An optional `--memo` flag that writes a short review note per cluster from the evidence.

## License

MIT.
