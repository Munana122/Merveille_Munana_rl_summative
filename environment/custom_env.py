"""TaxMate compliance-coaching environment.

The agent is TaxMate, a bilingual (Kinyarwanda / English) assistant for a small
business owner in Rwanda. Each step is one week of a calendar year. Every week
the agent chooses ONE intervention (or stays silent). The simulated owner then
decides, stochastically, whether to keep records, set money aside and file the
tax declarations that are open. Missing an RRA deadline triggers the fines set
out in the Tax Procedures Law (fixed fine + 20/40/60% of the tax due).

Why this is a sequential RL problem (not one-shot prediction):
  * Persistent, action-dependent state: literacy, record completeness, money
    set aside, engagement and notification fatigue all carry over between weeks
    and are changed by the agent's past actions.
  * Delayed trade-offs: teaching or record nudges cost attention now but pay off
    weeks later at a deadline; spamming reminders raises fatigue, lowers
    engagement and can make the owner abandon the app (terminal failure).
  * Deadlines open short (two-week) filing windows, so *when* to act matters as
    much as *what* to do.

Deadline calendar and fines are grounded in RRA guidance (see README), with the
amounts simplified; everything tunable lives in ``EnvConfig``.
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field, asdict

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# --------------------------------------------------------------------------- #
# Actions: every action maps to a concrete TaxMate product feature.
# --------------------------------------------------------------------------- #
ACTIONS: list[tuple[str, str]] = [
    ("WAIT", "Stay silent this week (lets notification fatigue recover)"),
    ("DEADLINE_REMINDER", "Push SMS/WhatsApp reminder for upcoming RRA deadlines"),
    ("EXPLAIN_KINYARWANDA", "Short lesson in Kinyarwanda on the next obligation (from the RRA knowledge base)"),
    ("EXPLAIN_ENGLISH", "Short lesson in English on the next obligation (from the RRA knowledge base)"),
    ("RECORDS_NUDGE", "Prompt the owner to log sales / EBM receipts in the app"),
    ("TAX_CALCULATOR", "Run the TaxMate calculator with the owner and suggest an amount to set aside"),
    ("FILING_WALKTHROUGH", "Step-by-step guided filing on RRA e-Tax / MyRRA in the chat page"),
    ("ESCALATE_ACCOUNTANT", "Book a paid accountant / connect to RRA call centre 3004"),
]
ACTION_NAMES = [a[0] for a in ACTIONS]
N_ACTIONS = len(ACTIONS)

# Bilingual message shown in the GUI for each action (please proof-read the Kinyarwanda).
ACTION_MESSAGES = {
    "WAIT": ("", ""),
    "DEADLINE_REMINDER": ("Reminder: {kind} is due on {due}.", "Wibuke: {kind} igomba kumenyekanishwa bitarenze {due}."),
    "EXPLAIN_KINYARWANDA": ("Lesson: what {kind} is and how to declare it.", "Isomo: {kind} ni iki n'uko imenyekanishwa."),
    "EXPLAIN_ENGLISH": ("Lesson: what {kind} is and how to declare it.", "Isomo: {kind} ni iki n'uko imenyekanishwa."),
    "RECORDS_NUDGE": ("Please log this week's sales and receipts.", "Andika ibyo wagurishije n'inyemezabuguzi z'iki cyumweru."),
    "TAX_CALCULATOR": ("Estimated {kind}: {amount:,.0f} RWF. Set it aside now.", "{kind} igereranyijwe: {amount:,.0f} RWF. Yizigamire ubu."),
    "FILING_WALKTHROUGH": ("Let's file {kind} together on e-Tax, step by step.", "Reka tumenyekanishe {kind} hamwe kuri e-Tax, intambwe ku yindi."),
    "ESCALATE_ACCOUNTANT": ("I've booked an accountant to help you file.", "Nagushakiye umucungamari ngo agufashe."),
}

OBLIGATION_KINDS = ["VAT", "PAYE", "CIT"]  # CIT = annual income tax return
BASE_YEAR = 2025  # non-leap calendar used for day arithmetic


def _doy(month: int, day: int) -> int:
    return (_dt.date(BASE_YEAR, month, day) - _dt.date(BASE_YEAR, 1, 1)).days


def day_to_str(day: int) -> str:
    day = int(max(0, min(day, 364)))
    return (_dt.date(BASE_YEAR, 1, 1) + _dt.timedelta(days=day)).strftime("%d %b")


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class EnvConfig:
    weeks: int = 52
    # --- RRA fines (Law N° 020/2023 on tax procedures, RRA guidance) ---
    fixed_fine_small: float = 50_000.0      # turnover <= 20M RWF
    fixed_fine_large: float = 100_000.0     # turnover  > 20M RWF
    late_tiers: tuple = (0.20, 0.40, 0.60)  # of tax due: <=30d, 31-60d, >60d late
    vat_threshold: float = 20_000_000.0     # VAT registration turnover threshold
    # --- reward shaping (1 reward unit = 25,000 RWF) ---
    rwf_per_unit: float = 25_000.0
    r_on_time: float = 5.0
    r_late_filed: float = 1.0
    r_message_cost: float = 0.1
    r_escalate_cost: float = 2.0            # ~50,000 RWF accountant fee
    r_wasted_walkthrough: float = 0.3
    r_churn: float = 15.0
    r_unfiled_at_end: float = 2.0
    max_fine_units_per_event: float = 10.0
    # --- owner behaviour ---
    churn_engagement: float = 0.12
    busy_week_prob: float = 0.15
    profile: str = "default"                # "default" | "hard" (generalisation test)


@dataclass
class Obligation:
    kind: str
    label: str
    opens: int
    due: int
    amount: float
    status: str = "upcoming"   # upcoming | open | late | filed_on_time | filed_late
    filed_day: int | None = None
    fine_tier: int = 0
    fines: float = 0.0
    awareness: float = 0.0
    amount_known: bool = False

    @property
    def unfiled(self) -> bool:
        return self.status in ("upcoming", "open", "late")


@dataclass
class OwnerState:
    literacy: float
    records: float
    engagement: float
    engagement_base: float
    fatigue: float
    cash: float
    connectivity: float
    lang_rw: bool
    turnover: float
    employees: int
    vat_registered: bool


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
class TaxMateEnv(gym.Env):
    """Gymnasium environment: TaxMate coaching a Rwandan small-business owner."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    OBS_LABELS = [
        "week_of_year",            # 0  calendar (t / 52)
        "days_to_next_deadline",   # 1  RRA calendar, /90 clipped
        "next_is_vat",             # 2  one-hot obligation type
        "next_is_paye",            # 3
        "next_is_cit",             # 4
        "next_window_open",        # 5  filing window open (period ended)
        "open_unfiled",            # 6  # open & on-time obligations / 3
        "late_outstanding",        # 7  # overdue unfiled obligations / 3
        "next_tax_due_log",        # 8  log10(est. amount RWF) / 7
        "records_completeness",    # 9  share of sales logged in app (noisy)
        "literacy_estimate",       # 10 in-chat quiz score (noisy)
        "read_rate",               # 11 EMA of message read receipts
        "messages_last_4w",        # 12 messages sent last 4 weeks / 4
        "next_awareness",          # 13 owner has read about next obligation
        "cash_set_aside",          # 14 fraction of next tax confirmed set aside
        "prefers_kinyarwanda",     # 15 onboarding profile
        "has_employees",           # 16 onboarding profile
        "vat_registered",          # 17 onboarding profile
        "fines_so_far_log",        # 18 log10(1 + fines RWF) / 7
        "turnover_log",            # 19 log10(turnover RWF) / 8
        "weeks_since_message",     # 20 /8 clipped
    ]
    OBS_DIM = len(OBS_LABELS)

    def __init__(self, render_mode: str | None = None, config: EnvConfig | None = None,
                 profile: str | None = None):
        super().__init__()
        self.cfg = config or EnvConfig()
        if profile is not None:
            self.cfg.profile = profile
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(self.OBS_DIM,), dtype=np.float32)
        self._renderer = None
        self.week = 0
        self.history: list[dict] = []

    # ------------------------------------------------------------------ setup
    def _sample_owner(self) -> OwnerState:
        r = self.np_random
        hard = self.cfg.profile == "hard"
        turnover = float(np.exp(r.normal(math.log(25e6), 0.8)))
        turnover = float(np.clip(turnover, 3e6, 3e8))
        vat = turnover > self.cfg.vat_threshold or hard
        employees = int(r.integers(1, 6)) if (hard or r.random() < 0.6) else 0
        eng = float(r.uniform(0.35, 0.6) if hard else r.uniform(0.55, 0.9))
        return OwnerState(
            literacy=float(r.uniform(0.05, 0.25) if hard else r.uniform(0.1, 0.5)),
            records=float(r.uniform(0.1, 0.35) if hard else r.uniform(0.2, 0.6)),
            engagement=eng, engagement_base=eng, fatigue=0.0,
            cash=float(r.uniform(0.05, 0.3)),
            connectivity=float(r.uniform(0.6, 0.9) if hard else r.uniform(0.75, 1.0)),
            lang_rw=bool(r.random() < 0.7),
            turnover=turnover, employees=employees, vat_registered=vat,
        )

    def _build_obligations(self) -> list[Obligation]:
        o, r = self.owner, self.np_random
        obs: list[Obligation] = []
        # Annual income tax return for the previous year: due 31 March.
        cit = o.turnover * 0.03 * float(r.uniform(0.8, 1.2))
        obs.append(Obligation("CIT", "Income tax return (prev. year)", 0, _doy(3, 31), cit))
        if o.vat_registered:  # quarterly VAT, due 15th of month after quarter
            q_amount = 0.18 * 0.3 * o.turnover / 4
            for label, open_m, due_m in [("VAT Q4 (prev. year)", 1, 1), ("VAT Q1", 4, 4),
                                         ("VAT Q2", 7, 7), ("VAT Q3", 10, 10)]:
                obs.append(Obligation("VAT", label, _doy(open_m, 1), _doy(due_m, 15),
                                      q_amount * float(r.uniform(0.7, 1.3))))
        if o.employees > 0:  # monthly PAYE, due 15th of the following month
            month_names = ["Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov"]
            for m in range(1, 13):
                obs.append(Obligation("PAYE", f"PAYE {month_names[m - 1]}", _doy(m, 1), _doy(m, 15),
                                      o.employees * 12_000.0 * float(r.uniform(0.8, 1.2))))
        obs.sort(key=lambda ob: ob.due)
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options and "profile" in options:
            self.cfg.profile = options["profile"]
        self.owner = self._sample_owner()
        self.obligations = self._build_obligations()
        self.week = 0
        self.read_rate = 0.6
        self.msg_log: list[int] = []        # 1 if a message was sent that week
        self.weeks_since_msg = 8
        self.total_fines = 0.0
        self.on_time = 0
        self.late = 0
        self.escalations = 0
        self.last_event: dict = {}
        self.history = []
        self._obs_noise = self.np_random.normal(0, 0.04, size=2)
        self._update_status(0, 7)
        snap = self.snapshot(action=None, reward=0.0, events=[])
        self.history.append(snap)
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._info()

    # ------------------------------------------------------------------ helpers
    def _day_range(self) -> tuple[int, int]:
        return 7 * self.week, 7 * self.week + 7

    def _update_status(self, d0: int, d1: int) -> None:
        for ob in self.obligations:
            if ob.status == "upcoming" and ob.opens < d1:
                ob.status = "open"

    def next_obligation(self) -> Obligation | None:
        d0, _ = self._day_range()
        pending = [ob for ob in self.obligations if ob.unfiled and ob.due >= d0]
        return min(pending, key=lambda ob: ob.due) if pending else None

    def _get_obs(self) -> np.ndarray:
        o = self.owner
        d0, d1 = self._day_range()
        nxt = self.next_obligation()
        obs = np.zeros(self.OBS_DIM, dtype=np.float32)
        obs[0] = self.week / self.cfg.weeks
        if nxt is not None:
            obs[1] = min((nxt.due - d0) / 90.0, 1.0)
            obs[2 + OBLIGATION_KINDS.index(nxt.kind)] = 1.0
            obs[5] = float(nxt.status == "open")
            obs[8] = math.log10(max(nxt.amount, 1.0)) / 7.0
            obs[13] = nxt.awareness
        else:
            obs[1] = 1.0
        obs[6] = min(sum(ob.status == "open" for ob in self.obligations) / 3.0, 1.0)
        obs[7] = min(sum(ob.status == "late" for ob in self.obligations) / 3.0, 1.0)
        obs[9] = o.records + self._obs_noise[0] * 0.5
        obs[10] = o.literacy + self._obs_noise[1]
        obs[11] = self.read_rate
        obs[12] = sum(self.msg_log[-4:]) / 4.0
        obs[14] = o.cash
        obs[15] = float(o.lang_rw)
        obs[16] = float(o.employees > 0)
        obs[17] = float(o.vat_registered)
        obs[18] = math.log10(1.0 + self.total_fines) / 7.0
        obs[19] = math.log10(o.turnover) / 8.0
        obs[20] = min(self.weeks_since_msg / 8.0, 1.0)
        return np.clip(obs, 0.0, 1.0)

    def _info(self) -> dict:
        return {
            "week": self.week, "on_time": self.on_time, "late": self.late,
            "fines_rwf": self.total_fines, "escalations": self.escalations,
            "n_obligations": len(self.obligations),
            "compliance_rate": self.on_time / max(1, len(self.obligations)),
            "engagement": self.owner.engagement, "churned": self.owner.engagement < self.cfg.churn_engagement,
        }

    def _fine_units(self, rwf: float) -> float:
        return min(rwf / self.cfg.rwf_per_unit, self.cfg.max_fine_units_per_event)

    # ------------------------------------------------------------------ step
    def step(self, action: int):
        action = int(action)
        assert self.action_space.contains(action), action
        cfg, o, r = self.cfg, self.owner, self.np_random
        name = ACTION_NAMES[action]
        d0, d1 = self._day_range()
        self._update_status(d0, d1)
        reward = 0.0
        events: list[str] = []
        busy = r.random() < cfg.busy_week_prob

        # ---- 1. agent intervention ------------------------------------------------
        nxt = self.next_obligation()
        open_obs = [ob for ob in self.obligations if ob.status in ("open", "late")]
        sent = action != 0
        read = False
        o.fatigue *= 0.75
        if sent:
            p_read = o.engagement * (1.0 - 0.6 * o.fatigue) * o.connectivity * (0.6 if busy else 1.0)
            read = r.random() < p_read
            self.read_rate = 0.8 * self.read_rate + 0.2 * float(read)
            self.weeks_since_msg = 0
            reward -= cfg.r_message_cost
        else:
            self.weeks_since_msg += 1
        self.msg_log.append(int(sent))

        fatigue_add = {0: 0.0, 1: 0.18, 2: 0.12, 3: 0.12, 4: 0.12, 5: 0.10, 6: 0.15, 7: 0.05}[action]
        if sent and not read:
            fatigue_add *= 0.5
        o.fatigue = min(1.0, o.fatigue + fatigue_add)

        if name == "ESCALATE_ACCOUNTANT":
            reward -= cfg.r_escalate_cost
            self.escalations += 1
        if name == "FILING_WALKTHROUGH" and not open_obs:
            reward -= cfg.r_wasted_walkthrough

        if read:
            if name == "DEADLINE_REMINDER":
                for ob in self.obligations:
                    if ob.unfiled and ob.due - d0 <= 21:
                        ob.awareness = min(1.0, ob.awareness + 0.7)
            elif name in ("EXPLAIN_KINYARWANDA", "EXPLAIN_ENGLISH"):
                match = (name == "EXPLAIN_KINYARWANDA") == o.lang_rw
                o.literacy += (0.12 if match else 0.04) * (1.0 - o.literacy)
                if nxt is not None:
                    nxt.awareness = min(1.0, nxt.awareness + (0.35 if match else 0.15))
            elif name == "RECORDS_NUDGE":
                o.records += 0.25 * (1.0 - o.records)
            elif name == "TAX_CALCULATOR":
                o.cash += 0.5 * o.records * (1.0 - o.cash)
                o.literacy += 0.03 * (1.0 - o.literacy)
                if nxt is not None:
                    nxt.awareness = min(1.0, nxt.awareness + 0.4)
                    nxt.amount_known = o.records > 0.4
            elif name == "FILING_WALKTHROUGH":
                o.literacy += 0.05 * (1.0 - o.literacy)
                for ob in open_obs:
                    p = (0.35 + 0.4 * o.records + 0.25 * o.literacy) * (0.6 + 0.4 * o.cash)
                    if r.random() < p:
                        reward += self._file(ob, d0, d1, events, via="walkthrough")
            elif name == "ESCALATE_ACCOUNTANT":
                for ob in open_obs:
                    if r.random() < 0.6 + 0.35 * o.records:
                        ob.amount_known = True
                        reward += self._file(ob, d0, d1, events, via="accountant")

        # ---- 2. owner acts on their own --------------------------------------------
        for ob in self.obligations:
            if ob.status not in ("open", "late"):
                continue
            urgency = 1.0 if ob.due < d1 else 0.0
            fear = 1.0 if ob.status == "late" else 0.0
            logit = (-3.0 + 2.5 * ob.awareness + 1.5 * o.records + 1.5 * o.literacy
                     + 1.0 * o.cash + 1.0 * urgency + fear)
            p = _sigmoid(logit) * (0.5 + 0.5 * o.engagement) * (0.5 if busy else 1.0)
            if r.random() < p:
                reward += self._file(ob, d0, d1, events, via="owner")

        # ---- 3. deadlines pass -> RRA fines ----------------------------------------
        for ob in self.obligations:
            if ob.status == "open" and ob.due < d1:
                ob.status = "late"
                fixed = cfg.fixed_fine_large if o.turnover > cfg.vat_threshold else cfg.fixed_fine_small
                fine = fixed + cfg.late_tiers[0] * ob.amount
                ob.fine_tier, ob.fines = 1, fine
                self.total_fines += fine
                reward -= self._fine_units(fine)
                events.append(f"MISSED {ob.label}: fine {fine:,.0f} RWF")
                o.engagement = max(0.0, o.engagement - 0.03)  # owner loses some trust
            elif ob.status == "late":
                days_late = d1 - ob.due
                tier = 1 + int(days_late > 30) + int(days_late > 60)
                if tier > ob.fine_tier:
                    extra = (cfg.late_tiers[tier - 1] - cfg.late_tiers[ob.fine_tier - 1]) * ob.amount
                    ob.fine_tier = tier
                    ob.fines += extra
                    self.total_fines += extra
                    reward -= self._fine_units(extra)
                    events.append(f"{ob.label} now >{30 * (tier - 1)} days late: +{extra:,.0f} RWF")

        # ---- 4. slow dynamics --------------------------------------------------------
        size = min(o.turnover / 1e8, 1.0)
        o.records = max(0.0, o.records - (0.03 + 0.03 * size))
        o.cash = max(0.0, o.cash - 0.02)
        for ob in self.obligations:
            ob.awareness *= 0.7
        if o.fatigue > 0.4:  # notification fatigue erodes engagement
            o.engagement -= 0.25 * (o.fatigue - 0.4)
        o.engagement += 0.02 * (o.engagement_base - o.engagement)
        o.engagement = float(np.clip(o.engagement, 0.0, 1.0))
        o.literacy = float(np.clip(o.literacy, 0.0, 1.0))
        o.records = float(np.clip(o.records, 0.0, 1.0))
        o.cash = float(np.clip(o.cash, 0.0, 1.0))
        self._obs_noise = self.np_random.normal(0, 0.04, size=2)

        # ---- 5. termination ----------------------------------------------------------
        self.week += 1
        terminated = o.engagement < cfg.churn_engagement
        truncated = self.week >= cfg.weeks and not terminated
        if terminated:
            reward -= cfg.r_churn
            events.append("Owner stopped using TaxMate (churn)")
        if terminated or truncated:
            outstanding = [ob for ob in self.obligations if ob.status == "late"]
            reward -= cfg.r_unfiled_at_end * len(outstanding)

        self.last_event = {"action": name, "read": read, "busy": busy, "events": events}
        snap = self.snapshot(action=action, reward=reward, events=events, read=read)
        self.history.append(snap)
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), float(reward), bool(terminated), bool(truncated), self._info()

    def _file(self, ob: Obligation, d0: int, d1: int, events: list, via: str) -> float:
        o, r = self.owner, self.np_random
        reward = 0.0
        if ob.status == "late":
            ob.status = "filed_late"
            self.late += 1
            reward += self.cfg.r_late_filed
            events.append(f"Filed {ob.label} LATE ({via})")
        else:
            ob.status = "filed_on_time"
            self.on_time += 1
            reward += self.cfg.r_on_time
            o.engagement = min(1.0, o.engagement + 0.04)  # successful help builds trust
            events.append(f"Filed {ob.label} on time ({via})")
        ob.filed_day = d0
        o.cash = max(0.0, o.cash - 0.4)
        # Understatement risk: filing with poor records and no calculator estimate.
        if not ob.amount_known and o.records < 0.4 and r.random() < 0.3 * (1.0 - o.literacy):
            fine = 0.10 * ob.amount
            self.total_fines += fine
            ob.fines += fine
            reward -= self._fine_units(fine)
            events.append(f"Understated {ob.label}: fine {fine:,.0f} RWF")
        return reward

    # ------------------------------------------------------------------ rendering / export
    def message_for(self, action: int | None) -> tuple[str, str]:
        if action is None or action == 0:
            return ("", "")
        nxt = self.next_obligation()
        kind = nxt.kind if nxt else "tax"
        due = day_to_str(nxt.due) if nxt else "-"
        amount = nxt.amount if nxt else 0.0
        en, rw = ACTION_MESSAGES[ACTION_NAMES[action]]
        return en.format(kind=kind, due=due, amount=amount), rw.format(kind=kind, due=due, amount=amount)

    def snapshot(self, action: int | None, reward: float, events: list, read: bool = False) -> dict:
        o = self.owner
        en, rw = self.message_for(action)
        return {
            "week": self.week, "date": day_to_str(7 * self.week),
            "action": ACTION_NAMES[action] if action is not None else None,
            "message_en": en, "message_rw": rw, "read": read,
            "reward": float(reward), "events": list(events),
            "owner": {"literacy": o.literacy, "records": o.records, "engagement": o.engagement,
                      "fatigue": o.fatigue, "cash": o.cash, "lang_rw": o.lang_rw,
                      "turnover": o.turnover, "employees": o.employees, "vat": o.vat_registered},
            "obligations": [{"kind": ob.kind, "label": ob.label, "due": ob.due, "opens": ob.opens,
                             "status": ob.status, "amount": ob.amount, "fines": ob.fines}
                            for ob in self.obligations],
            "fines_total": self.total_fines, "on_time": self.on_time, "late": self.late,
        }

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from environment.rendering import PygameRenderer
            self._renderer = PygameRenderer(fps=self.metadata["render_fps"],
                                            offscreen=self.render_mode == "rgb_array")
        return self._renderer.draw(self.history[-1], self.history,
                                   rgb_array=self.render_mode == "rgb_array")

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def config_dict(cfg: EnvConfig) -> dict:
    return asdict(cfg)
