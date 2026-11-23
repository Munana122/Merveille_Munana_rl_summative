# TaxMate RL: teaching an agent when and how to help a small business file taxes on time

**Mission:** TaxMate is a bilingual (Kinyarwanda / English) AI assistant that helps small business owners in Rwanda understand their tax obligations, so they stop paying fines caused by missing or late information.

**This project** trains a reinforcement-learning agent to act as TaxMate's *coaching policy*. Every week of the tax year it decides which intervention to send to a business owner (or whether to stay silent), and the aim is to maximise on-time RRA filings without overwhelming the owner. Four TorchRL algorithms are compared on the same custom environment: **DQN, REINFORCE, PPO and A2C**.

---

## Quick start (uv only)

```bash
git clone https://github.com/<your-username>/<student_name>_rl_summative.git
cd <student_name>_rl_summative
uv sync                      # creates .venv and installs everything from pyproject.toml / uv.lock
uv run main.py               # plays the best trained agent: pygame GUI + verbose terminal + 3D replay
```

| Command | What it does |
|---|---|
| `uv run main.py` | Best saved agent plays one year (GUI window + week-by-week terminal log). Writes `assets/replay.html` (three.js 3D replay). |
| `uv run main.py play --algo ppo` | Plays the best run of one algorithm (`dqn`, `reinforce`, `ppo`, `a2c`, `rule_based`, `random`). |
| `uv run main.py play --profile hard --episodes 3` | Plays on the harder owner profile that was never used in training. |
| `uv run main.py train --algo all --sweep --jobs 4` | Runs all 4 × 10 hyperparameter experiments (100k frames each). |
| `uv run main.py train --algo dqn --runs 0 --frames 20000` | Quick smoke test of one run. |
| `uv run main.py analyze` | Produces the report figures and hyperparameter tables in `assets/`. |
| `uv run main.py evaluate` | Compares the best agents with the rule-based and random baselines. |
| `uv run main.py recommend` | Prints the JSON advice payload the TaxMate app would receive (integration demo). |
| `uv run pytest` | Environment tests. |

GUI controls: **space** pauses and resumes the playback, and closing the window stops it.

---

## Environment (`environment/custom_env.py`)

One **episode = one calendar year (52 weekly steps)** for one simulated business. The obligations come from the RRA calendar:

| Obligation | Who | Filing window → deadline |
|---|---|---|
| Annual income tax return (previous year) | everyone | 1 Jan → **31 Mar** |
| VAT, quarterly | turnover > 20M RWF (VAT registered) | 1st → **15th** of the month after each quarter (15 Jan, 15 Apr, 15 Jul, 15 Oct) |
| PAYE, monthly | businesses with staff | 1st → **15th** of the following month |

Missing a deadline triggers the RRA fines: a **fixed fine** (50,000 RWF if turnover ≤ 20M, otherwise 100,000) plus **20% of the tax due** if the filing is up to 30 days late, rising to **40%** at 31–60 days and **60%** beyond 60 days. Filing with poor records and no calculator estimate carries a 10% **understatement** risk. Tax amounts are simplified estimates generated from turnover. All parameters live in `EnvConfig`.

### Action space: `Discrete(8)`. Each action is a TaxMate feature

| # | Action | Real-world TaxMate feature | Main effect in the simulation |
|---|---|---|---|
| 0 | WAIT | send nothing | notification fatigue recovers |
| 1 | DEADLINE_REMINDER | SMS / WhatsApp push | raises awareness of deadlines in the next 3 weeks |
| 2 | EXPLAIN_KINYARWANDA | lesson from the RRA knowledge base, in Kinyarwanda | raises literacy (strong if the owner prefers Kinyarwanda) |
| 3 | EXPLAIN_ENGLISH | the same lesson in English | raises literacy (strong if the owner prefers English) |
| 4 | RECORDS_NUDGE | "log this week's sales / EBM receipts" | improves record completeness |
| 5 | TAX_CALCULATOR | calculator run with the owner, with an amount to set aside | more money set aside, amount known (no understatement) |
| 6 | FILING_WALKTHROUGH | guided e-Tax / MyRRA filing in the chat page | files the open obligations; success depends on records, literacy and cash |
| 7 | ESCALATE_ACCOUNTANT | paid accountant / RRA call centre 3004 | files with high probability, but costs about 50,000 RWF (−2 reward) |

A message only has an effect if the owner reads it. The chance of reading it is engagement × (1 − 0.6·fatigue) × connectivity, and it is lower in a busy market week.

### Observation space: `Box(0, 1, (21,))`

Every feature is something the TaxMate app can actually know. The *source* column is the provenance. The *update* column is how often the value refreshes. Every feature reaches the agent through `TaxMateEnv._get_obs()`, then the TorchRL `GymWrapper`, then the `"observation"` tensor fed to the network.

| # | Feature | Meaning | Encoding / range | Source (real app → simulation rule) | Update |
|---|---|---|---|---|---|
| 0 | week_of_year | position in the tax year | t/52 ∈ [0,1] | system clock | weekly |
| 1 | days_to_next_deadline | days until the nearest unfiled deadline | days/90, clipped | RRA calendar applied to the business profile | weekly |
| 2–4 | next_is_vat / paye / cit | type of that obligation | one-hot {0,1} | RRA calendar | weekly |
| 5 | next_window_open | the filing period has ended, so it can be filed now | {0,1} | RRA calendar | weekly |
| 6 | open_unfiled | obligations currently fileable and not late | count/3, clipped | obligation tracker | weekly |
| 7 | late_outstanding | overdue obligations still unfiled | count/3, clipped | obligation tracker | weekly |
| 8 | next_tax_due_log | estimated amount of the next tax | log10(RWF)/7 | TaxMate calculator estimate | weekly |
| 9 | records_completeness | share of sales logged in the app | [0,1] + small noise | sales / EBM log in the app | weekly |
| 10 | literacy_estimate | owner's tax understanding | [0,1] + noise | in-chat quiz answers | after lessons |
| 11 | read_rate | how reliably the owner reads messages | EMA of read receipts ∈ [0,1] | WhatsApp/SMS read receipts | per message |
| 12 | messages_last_4w | recent message volume | count/4 | send log | weekly |
| 13 | next_awareness | owner has recently read about the next obligation | [0,1], decays ×0.7/week | read receipts on reminders/lessons | weekly |
| 14 | cash_set_aside | share of the next tax confirmed as set aside | [0,1] | owner confirmation in the calculator | after calculator |
| 15 | prefers_kinyarwanda | language preference | {0,1} | onboarding profile | static |
| 16 | has_employees | PAYE applies | {0,1} | onboarding profile | static |
| 17 | vat_registered | VAT applies | {0,1} | onboarding profile | static |
| 18 | fines_so_far_log | fines incurred this year | log10(1+RWF)/7 | obligation tracker | weekly |
| 19 | turnover_log | business size | log10(RWF)/8 | onboarding profile | static |
| 20 | weeks_since_message | time since last contact | weeks/8, clipped | send log | weekly |

Hidden state that the agent does **not** see directly: true literacy, true record completeness, engagement, fatigue, connectivity and busy-week shocks. The agent has to infer them from the noisy proxies above.

### Rewards (1 unit ≈ 25,000 RWF)

| Event | Reward |
|---|---|
| Obligation filed on time | **+5** |
| Obligation filed late (better than never) | +1 |
| Fines (fixed, 20/40/60% tiers, understatement) | −fine / 25,000 RWF (capped at −10 per event) |
| Any message sent | −0.1 (owner's attention is a cost) |
| Escalation to accountant | −2 (≈ 50,000 RWF fee) |
| Walkthrough when nothing is open | −0.3 |
| Owner churns (stops using TaxMate) | −15 |
| Each obligation still unfiled at year end | −2 |

### Start state

On reset, a random business is sampled: turnover from a log-normal centred near 25M RWF; VAT registration if turnover is above 20M; staff in 60% of businesses; a 70% Kinyarwanda preference; initial literacy, records, engagement, cash and connectivity. The episode starts on 1 January, with the previous year's income tax return (and Q4 VAT, if registered) already open. The `hard` profile, used only to test generalisation, has lower literacy, records and engagement, more busy weeks, and always has both VAT and PAYE.

### Terminal conditions

- **Truncation:** 52 weeks have passed (end of the tax year).
- **Termination:** engagement drops below 0.12, meaning the owner abandons the app (−15). This usually happens after too many messages raise fatigue, or after repeated missed deadlines erode trust.

### Why RL, and not a fixed schedule or a classifier?

The state persists and the agent's actions change it. Lessons and record nudges cost attention now but only pay off weeks later, at a deadline. Every message raises fatigue, and fatigue lowers the chance that later, more important messages get read; past a point it ends the relationship altogether. Filing windows are only two weeks long, so *when* the agent acts matters as much as *what* it does, and the right action depends on hidden owner traits that it can only infer from the owner's responses. That is a sequential decision problem with delayed, stochastic consequences. A one-shot predictor cannot plan across those trade-offs, and the rule-based baseline (`environment/baselines.py`) shows how far a hand-written schedule gets.

---

## Visualisation (`environment/rendering.py`)

- **pygame dashboard** (live, shown during `uv run main.py`): the RRA deadline calendar coloured by status, the shop and owner, the agent's bilingual message with its read receipt, the owner-state bars, the fines and on-time counters, an event log and the cumulative reward curve.
- **three.js 3D replay** (`assets/replay.html`, open in any browser): the year is laid out as a ring of 52 week tiles, with obligation towers whose height is set by the tax amount and whose colour shows the filing status. The TaxMate orb moves round the year and pulses in the colour of each action, and a ring around the shop glows according to the owner's engagement. It has play, pause and scrub controls.

## Algorithms (`training/`, all built on TorchRL)

| File | Algorithm | TorchRL components |
|---|---|---|
| `dqn_training.py` | DQN (optionally Double DQN) | `GymWrapper`, `SyncDataCollector`, `QValueActor`, `EGreedyModule`, `ReplayBuffer`, `DQNLoss`, `HardUpdate` / `SoftUpdate` |
| `pg_training.py` | REINFORCE | `ProbabilisticActor`, `env.rollout`; Monte-Carlo returns and baseline written out explicitly |
| `pg_training.py` | PPO | `ProbabilisticActor`, `ValueOperator`, `GAE`, `ClipPPOLoss`, `SamplerWithoutReplacement` |
| `pg_training.py` | A2C | `ProbabilisticActor`, `ValueOperator`, `GAE`, `A2CLoss` |

The hyperparameter sweeps are defined in `training/sweeps.py`: **10 runs per algorithm, each with 100,000 environment frames (~1,900 years) and the same seed**. Each run changes one or two settings from that algorithm's baseline. Every run logs to `logs/<algo>/`, saves its model to `models/dqn/` or `models/pg/`, and is evaluated greedily on **30 unseen seeds** and on the **hard profile**.

## Integration with the TaxMate app

Models are saved as plain PyTorch state dicts, so they can be loaded without TorchRL. `training/policy_io.py → TaxMateAdvisor.recommend()` takes an owner's weekly state and returns the recommended action, its description, the bilingual message and the next obligation as JSON (`uv run main.py recommend`). The TaxMate backend's weekly scheduler could call this directly. The three.js replay reads the same JSON trajectory format.

## Project structure

```
├── pyproject.toml / uv.lock / .python-version
├── main.py                     # play / train / analyze / evaluate / recommend
├── environment/
│   ├── custom_env.py           # TaxMateEnv (Gymnasium)
│   ├── rendering.py            # pygame dashboard + three.js export
│   ├── threejs_template.html
│   └── baselines.py            # random + rule-based policies
├── training/
│   ├── dqn_training.py
│   ├── pg_training.py          # REINFORCE, PPO, A2C
│   ├── sweeps.py               # 4 × 10 hyperparameter configs
│   ├── common.py               # env factory, networks, evaluation, logging
│   ├── analyze.py              # report figures + tables
│   └── policy_io.py            # TaxMateAdvisor integration API
├── models/dqn/, models/pg/     # trained models (.pt)
├── logs/                       # per-run CSV + JSON summaries
├── assets/                     # figures, tables, replay.html
└── tests/test_env.py
```

## Sources for the tax rules

- RRA: VAT is declared and paid by the 15th of the month after the period (quarterly declaration allowed for turnover below 200M RWF).
- RRA / PwC tax summaries: PAYE is declared and paid by the 15th of the following month.
- Law N° 020/2023 on tax procedures and RRA penalty guidance: fixed fines, and the 20% / 40% / 60% administrative fines for being ≤30, 31–60 and >60 days late.

The amounts and owner behaviour in the simulation are modelling assumptions, documented in `EnvConfig` and in the report.
