# Landing Page Visitor Intent Segmentation
## Data Scientist Test Task — Analysis & Recommendations

**Dataset:** `lp_sessions.csv` — 20,040 sessions (Feb–Mar 2026)  
**Code:** `lp_intent_analysis.ipynb`

---

## Executive summary

Three questions were asked. Here are the direct answers:

| Question | Answer |
|---|---|
| Segment visitors into intent tiers | Done — **Low (67%) / Medium (23%) / High (10%)** using a logistic model on session behavior (AUC 0.88 pre-form) |
| Is variant B better or worse? | **Better** — but raw numbers lie; B received 80% mobile traffic vs 42% for A, which suppressed its raw conversion rate. After adjusting for device mix, B wins on both conversion (OR 1.67, p < 0.001) and appointments per session (OR 1.97, p < 0.001). |
| Which segments produce the best leads? | A **volume vs quality inversion**: High-intent visitors convert most (25%) but produce the lowest-quality leads (19% appt rate). Low-intent converters are rare (0.7%) but book appointments at 40%. Medium-intent is the sweet spot for balanced performance. |

---

## 1. Data quality findings

Before any analysis, we validated the dataset:

- **No duplicate session IDs** — data is at the right grain.
- **Structural NaN in `appointment_set`**: ~19k missing values are expected — this field only exists for converted sessions (leads). Not a data error.
- **~2% missing `scroll_depth_pct`, ~1.5% `time_to_first_scroll_sec`**: imputed with the column median. Robust to the right-skewed distributions we observed.
- **~15 sessions with 50+ clicks** — possibly bots or tag-firing issues. Not dropped (insufficient evidence) but flagged for monitoring.
- **Class imbalance**: 4.4% conversion rate → ~22:1 imbalance. All models use `class_weight='balanced'`; evaluation metric is AUC-ROC, not accuracy.

---

## 2. What the EDA revealed

### Behavioral signal distributions

All engagement metrics (duration, scroll, sections viewed) are heavily **right-skewed**: most sessions are short and shallow, with a long tail of deeply engaged visitors. This long tail is where conversions live.

### Strongest predictors of conversion

Ranked by correlation with `converted`:

| Signal | Correlation | Interpretation |
|---|---|---|
| `form_field_interactions` | +0.81 | Once they touch the form, they almost always submit |
| `form_started` | +0.46 | Reaching the form is the critical funnel step |
| `scroll_depth_pct` | +0.27 | Deeper scroll → more intent |
| `sections_viewed` | +0.27 | Reading more content signals genuine interest |
| `session_duration_sec` | +0.24 | More time = more consideration |
| `time_to_first_scroll_sec` | −0.12 | Fast first scroll = reflexive bounce, not engagement |

The negative sign on `time_to_first_scroll_sec` is counter-intuitive at first: visitors who scroll quickly *right away* are more likely skimming or bouncing, whereas deliberate visitors take a few seconds before engaging.

### Conversion funnel drop-off

| Stage | Sessions | Drop-off |
|---|---|---|
| All sessions | 20,040 | — |
| Scrolled > 10% | ~17,500 | −13% |
| Viewed ≥ 2 sections | ~13,700 | −22% |
| Scrolled > 50% | ~7,200 | −47% |
| Form started | 1,697 | −76% |
| Converted (lead) | 880 | −48% from form start |
| Appointment set | 218 | −75% from lead |

The biggest drop-offs are at **mid-page engagement** (getting past 2 sections) and at **form submission** (only 52% who start the form complete it). Both are high-value optimization targets.

### Traffic channel breakdown

| Source | Conversion rate | Share of sessions |
|---|---|---|
| Google | 9.1% | ~47% |
| Facebook | 1.2% | ~53% |

Google converts at **7.6× the rate of Facebook**. Budget allocation should be evaluated on cost-per-appointment, not cost-per-click. Until Facebook's full cost structure is known, we cannot say it is less efficient — but the conversion gap is large enough to warrant investigation.

---

## 3. Intent segmentation

### Why a model, not rules

Hand-crafted thresholds ("scroll > 50% AND duration > 60s = high intent") are brittle and arbitrary. A logistic regression learns the *optimal linear combination* of signals from conversion data, produces a calibrated probability score, and is fully interpretable.

### Two models for two contexts

| Model | Features | CV AUC | When to use |
|---|---|---|---|
| **Full pre-conversion** | Duration, scroll, clicks, sections, time-to-scroll, returning, **form_started** | 0.966 | Post-hoc CRO analysis |
| **Early-session** | Duration, scroll, clicks, sections, time-to-scroll, returning | **0.881** | Real-time scoring before any form interaction |

`form_started` alone raises AUC from 0.88 to 0.97 — it is overwhelmingly predictive. This is expected (touching the form is the last step before converting). For real-time use we deliberately exclude it.

### Tier definitions

Tiers are assigned by percentile cuts on the early-session score:
- **Low**: bottom 67% — most sessions are here; minimal engagement
- **Medium**: 67th–90th percentile — moderate engagement, the optimization sweet spot
- **High**: top 10% — deeply engaged; most likely to convert quickly

### Validation

K-Means clustering (k=3, same features, completely different algorithm) produces tiers with the same Low/Medium/High conversion ordering — confirming the segmentation reflects genuine structure in the data, not a modeling artifact.

---

## 4. A/B test — LP variant A vs B

### Step 1: Raw numbers (misleading)

| Metric | Variant A | Variant B |
|---|---|---|
| Sessions | 8,820 | 11,220 |
| Conversion rate | 4.54% | 4.28% |
| Appt rate (leads) | 22.0% | 27.1% |
| Appointments / session | 1.00% | 1.16% |

Chi-square p-value on conversion: **0.40** — not statistically significant. On the surface: A looks slightly better on volume, B slightly better on quality. Inconclusive.

### Step 2: The confound

| | Variant A | Variant B |
|---|---|---|
| Mobile share | 42% | **80%** |
| Desktop conversion | — | — |
| Mobile conversion | — | — |

Desktop converts at ~2× the rate of mobile in this dataset. Variant B was shown predominantly to mobile users. Comparing raw rates is **unfair to B** — it penalises B for the *audience it received*, not its design quality.

### Step 3: Adjusted analysis

Logistic regression controlling for device type, traffic source, and geo region:

| Outcome | Adjusted OR for B | 95% CI | p-value |
|---|---|---|---|
| Conversion | **1.67×** | 1.44–1.93 | < 0.001 |
| Appointments / session | **1.97×** | 1.48–2.63 | < 0.001 |
| Appt rate given lead | 1.24× | 0.87–1.77 | 0.24 |

After adjustment, **Variant B significantly outperforms A** on both conversion and the downstream business metric (appointments per session). The effect on appointment rate per lead is directionally positive but does not reach significance at the current sample size (~880 leads split across variants).

### Recommendation: Keep B

Do not roll back to A. The raw numbers were a mirage caused by unequal traffic routing. If leadership wants a clean confirmation, run a properly stratified A/B test (randomise by device × source stratum) for 2 weeks.

**Open question:** Was the mobile-heavy B allocation intentional (e.g., B was used for mobile campaigns)? If so, the comparison was never apples-to-apples and B should be evaluated in its actual deployment context.

---

## 5. Lead quality by segment

### The volume–quality inversion

| Tier | Conversion rate | Appt rate (given lead) | Appt / session |
|---|---|---|---|
| **High** | 25.4% | 19.5% | 4.94% |
| **Medium** | 5.9% | 29.2% | 1.74% |
| **Low** | 0.7% | 40.2% | 0.29% |

The pattern is striking and actionable:
- **High-intent visitors** are closest to buying — they convert in large numbers but once they submit a lead, they are less likely to book. They may have high information needs already met by the LP (they filled the form as a transaction, not from genuine urgency).
- **Low-intent visitors who convert** are rare but deliberate. They spent time, were cautious, and when they did act, they followed through. **40% booked an appointment** — double the rate of high-intent leads.
- **Medium-intent** is the operational sweet spot: reasonable volume (6% CVR) at decent quality (29% appt rate), producing the highest absolute appointment count.

### Where appointments actually come from

Despite High-intent visitors having the highest conversion rate, the **majority of total appointments come from Medium-intent sessions** — because that tier has 23% of all traffic. CRO resources should therefore be focused on converting Medium-intent visitors.

### Budget implications

If the goal is **lead volume**: optimise toward high-intent signals (deep scroll, multi-section engagement). Bid-up sessions from Google, which skews toward this profile.

If the goal is **appointments** (the real revenue metric): the Medium-intent segment is highest value per optimization dollar. Low-intent converters are a secondary but under-served opportunity — a softer CTA (click-to-call, callback form) may unlock more of them without requiring high engagement from a full form.

---

## 6. Real-time scoring — stretch goal

### What changes in real time

The analysis so far is batch (end-of-session). The real-time challenge is that we only have *partial* data — signals accumulate as the session unfolds.

### Model AUC at each time window

| Stage | Features available | CV AUC |
|---|---|---|
| T=0s (metadata only) | Returning visitor | 0.53 |
| T=5s (first scroll) | + time_to_first_scroll | 0.67 |
| T=15s | + scroll %, clicks | 0.78 |
| T=30s | + sections viewed | 0.84 |
| T=60s (full early) | All 6 early features | 0.88 |
| With form_started | + form interaction | 0.97 |

By **30–60 seconds** into a session — long before a form is typically touched — we can score intent with **AUC 0.84–0.88**. This is actionable for ad platform feedback loops.

### Proposed architecture

```
Browser JS SDK
  → events: scroll_milestone, section_view, click, heartbeat (5s)
  → Kafka / Kinesis event stream
  → Session feature store (Redis HASH, TTL = 30 min)
      key: session_id
      fields: scroll_depth_pct, sections_viewed, num_clicks, ...
  → Scoring service (FastAPI)
      loads sklearn Pipeline at startup
      GET /score/{session_id} → {"score": 0.23, "tier": "Medium"}
      p99 latency target: <10ms
  → Downstream consumers:
      ├─ Google Enhanced Conversions API  →  value-based bidding
      ├─ Meta CAPI  →  custom "high_intent_session" event
      └─ On-page rules engine  →  dynamic CTA, chat trigger
```

### Retraining & monitoring
- **Retrain weekly** on a 4-week sliding window of completed sessions.
- **Calibration check**: plot mean(predicted score) vs actual CVR by decile weekly. If they diverge > 5pp, trigger retraining.
- **Feature drift alert**: if any feature distribution shifts > 2 SD from the 30-day baseline, page the data team.
- **Shadow mode first**: run the real-time scorer in read-only mode for 2 weeks, comparing its tier assignments to batch before any live use.

---

## 7. Recommended next steps

| Priority | Action | Owner | Expected impact |
|---|---|---|---|
| High | Surface intent tier on CRO dashboard (daily Low/Med/High breakdown) | Data | Gives team a leading indicator |
| Medium | Run stratified A/B test (device × source randomisation) | CRO + Eng | Clean confirmation of B's advantage |
| Medium | Prototype real-time scorer → shadow mode | Data + Eng | Enables value bidding on ad platforms |
| Medium | Facebook cost-per-appointment analysis | Media | 1.2% CVR vs 9.1% Google needs full cost view |
| Low | Test click-to-call / callback CTA for Low-intent visitors | CRO | Unlock the high-quality tail (40% appt rate) |
| Low | Investigate 15 high-click sessions (50+ clicks) | Data | Possible bot traffic or tracking bug |

---

## Appendix

- **Notebook**: `lp_intent_analysis.ipynb` — Full analysis
- **Figures**: `outputs/figures/` 
- **Tables**: `outputs/tables/` (segment summaries, per-session scores)
- **Requirements**: `requirements.txt` + Python 3.13, venv at `.venv/`
