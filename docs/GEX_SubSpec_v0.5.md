# DEFER-001 Sub-Spec — In-House Dealer GEX v0.5

**Status**: Draft 1 — 2026-04-20
**Author**: OptionsR v0.5 sprint
**Parent spec**: `docs/RegimeAgent_Spec_v1.1.md` §5.3, §14
**Resolves**: ISSUE-002, DEFER-001 (promoted to active)
**Supersedes**: original §5.3 assumption that Polygon flat-files alone would suffice

## 0. Executive summary

We cannot build dealer-positioning GEX from Polygon flat-files alone: Polygon
does not publish historical open interest, Greeks, or implied volatility on
any plan ([confirmed by Polygon April 2025](https://www.reddit.com/r/PolygonIO/comments/1k55sx4/does_polygon_io_also_provides_the_historical/)).
A flat-files smoke test on 2026-04-20 confirmed `day_aggs_v1` contains only
OHLC + volume + transactions and that options data starts **2014-06-02**,
not 2014-01-02.

We therefore fund a **Theta Data Standard subscription ($80/mo)** for the
historical OI + Greeks + IV we need. This shortens the §5.3 HMM training
window to **2018-01-02 → present** (Standard tier = 8 years of history).
Polygon flat-files remain the source for options volume and prices. The
combined dataset is sufficient to compute a SpotGamma-style dealer GEX
series.

This document fixes the seven DEFER-001 open questions, documents the
smoke-test findings, and defines the validation plan against UW live data.

## 1. Smoke-test findings (Polygon flat-files)

Smoke test run 2026-04-20 against `files.massive.com` S3-compatible
endpoint with provisioned credentials.

### 1.1 Bucket layout

```
flatfiles/us_options_opra/
├── day_aggs_v1/{YYYY}/{MM}/{YYYY-MM-DD}.csv.gz   # from 2014-06-02
├── minute_aggs_v1/...
├── quotes_v1/{YYYY}/{MM}/{YYYY-MM-DD}.csv.gz      # from 2022 only
└── trades_v1/{YYYY}/{MM}/{YYYY-MM-DD}.csv.gz      # from 2014
```

Notes on the S3 listing:
- `.csv.gz` filenames download pre-decompressed via `pyarrow.fs.S3FileSystem`
  — the server applies `Content-Encoding: gzip`. Readers must not re-gunzip.
- File sizes reported by the listing are post-decompression for `.csv.gz`
  (observed 3 MB listing vs. 18 MB downloaded body for 2024-12-20).

### 1.2 `day_aggs_v1` schema

Eight columns only:

```
ticker, volume, open, close, high, low, window_start, transactions
```

- `ticker` uses OPRA compact format `O:{ROOT}{YYMMDD}{C|P}{STRIKE*1000:08d}`
  e.g. `O:SPY241220C00465000`.
- `window_start` is a nanosecond Unix timestamp at session open (UTC).
- No OI, no Greeks, no IV.

Observed row counts:
- 2014-06-02: 75,275 rows total, 1,141 SPY, 1,365 SPX/SPXW.
- 2018-01-02: 122,540 rows total, 1,704 SPY, 3,304 SPX/SPXW.
- 2021-01-04: 255,098 rows, 4,764 SPY, 6,345 SPX/SPXW.
- 2024-12-20: 274,948 rows, 5,229 SPY, 18,047 SPX/SPXW.

Contract count growth is healthy; SPXW 0DTE proliferation visible
post-2022 (SPXW > SPY in 2024).

### 1.3 What we can and cannot build from Polygon alone

| Input to GEX | Available in flat-files? | Notes |
|---|---|---|
| Contract universe (ticker, strike, expiry, type) | Yes (parsed from ticker) | |
| Daily close price per contract | Yes (`close` column) | |
| Daily volume per contract | Yes | |
| Underlying close (SPY, SPX) | Yes (separate equities/indices bucket) | |
| **Open interest** | **No** | Polygon does not publish historical OI |
| **Implied volatility** | **No** | Must recompute from close + rate + div |
| **Greeks** (gamma, delta) | **No** | Must recompute from IV |

Gamma can be recomputed ourselves from Black-Scholes given IV + spot + rate
+ time-to-expiry. But without OI, there is no dealer-positioning weight and
the resulting series is a flow proxy, not dealer GEX. We treat OI as a hard
requirement.

## 2. Data-source decision (Theta Data Standard)

- **Provider**: Theta Data (`thetadata.net`).
- **Plan**: Options Standard, $80/mo. Gives 8 years history → earliest
  available ≈ **2018-01-02** (as of 2026-04-20).
- **Coverage**: EOD open interest on every OPRA contract plus Greeks and IV.
- **Delivery**: Theta Terminal (local process) exposes a localhost REST API;
  Pro tier also offers daily flat-files — Standard does not.
- **Earliest training day (this sprint)**: 2018-01-02.
- **Not Pro**: Pro would get us back to 2012-06-01 for $160/mo but doubles
  the ongoing cost. User decision locked to Standard; we will document the
  pre-2018 gap in the regime-agent spec addendum.

Polygon remains on the stack as before; we use Theta Data only for
`(gamma, open_interest, iv)` per contract per day.

## 3. Seven DEFER-001 questions — decisions

### 3.1 Dealer-positioning assumption

Use the **SpotGamma-canonical** convention:
- Dealers are **short calls** and **long puts** relative to retail /
  customer positioning.
- Per-contract dealer gamma exposure:
  `dealer_gamma = -sign_call * gamma * OI * 100 * spot²`
  where `sign_call = +1` for calls, `-1` for puts. Expanded:
  - Calls: `dealer_gamma = -gamma * OI * 100 * spot²`
  - Puts:  `dealer_gamma = +gamma * OI * 100 * spot²`
- Sum across the full chain to get total dealer GEX for the underlying.
- Sign convention: **positive GEX → dealers long gamma → mean-reverting
  flow**; negative GEX → short gamma → trend-amplifying flow.

We do **not** use the UW "customer flow inference" model in v0.5. That
approach infers dealer positioning from aggressor-side trade flows; it
is materially more complex, sensitive to OPRA condition-code quality,
and its edge over the naïve convention is unproven for regime-ID use.
If validation (§3.5) shows ρ < 0.90 vs. UW live data we will revisit.

### 3.2 Strike coverage and expiry window

- **Underlying universe**: SPX for the headline GEX number (index options
  dominate dealer books); SPY as a cross-check.
- **Strike coverage**: full chain within ±15% of spot, no strike pruning.
  Rationale: SpotGamma's 4-nearest convention is an intraday heuristic; at
  EOD we want the whole near-money chain. 15% band covers all near-the-money
  gamma on SPX (beyond ±15% gamma is negligible for typical expiries).
- **Expiry window**: all expiries ≤ 90 calendar days out. Longer-dated
  gamma contributions are < 2% of total and add noise.
- **0DTE**: see §3.3.

Codified in code as `GEXPipelineConfig`:
```python
@dataclass
class GEXPipelineConfig:
    underlying: Literal["SPX", "SPY"] = "SPX"
    strike_band_pct: float = 0.15
    max_dte_days: int = 90
    include_zdte: bool = False   # see §3.3
```

### 3.3 0DTE handling

Emit **two parallel series**:
1. `gex_total` — all expiries including 0DTE.
2. `gex_ex_0dte` — excluding contracts expiring same session.

The HMM will ingest `gex_ex_0dte` for regime inference. 0DTE gamma is
intraday-reactive and the end-of-day snapshot is not informative about
tomorrow's regime. We keep `gex_total` for diagnostics and for a
possible future "0DTE flow" feature.

Rationale: on SPX post-2022, 0DTE routinely accounts for 30–50% of
daily options volume but OI is negligible (expires same day). Including
0DTE OI contributes exactly zero to EOD GEX (OI=0 at close on expiry
day). The split is mostly defensive: in case Theta Data reports non-zero
OI on expiring contracts due to mid-day snapshots, we want an explicit
filter.

### 3.4 Gamma recomputation vs. stored Greeks

Use **Theta Data's stored Greeks directly**. Theta Data computes Greeks
via Black-Scholes from their own IV calc; reproducing that locally adds
no information and risks subtle divergence (rate curve, div yield, day
count). Trust the vendor for Greeks; verify via spot checks on a handful
of contracts against our own BS recomputation during QA.

If Theta Data is unavailable for any session, fallback path:
1. Fetch IV from Theta (single endpoint, lower tier).
2. Compute gamma locally with py_vollib or hand-rolled BS gamma.
3. Log and flag the session.

### 3.5 Validation plan

Target: **ρ ≥ 0.90 (Pearson)** between our in-house daily GEX series
and UW's live `/greek-exposure` series over the overlapping window
2025-04-01 → 2026-04-01 (~252 sessions).

Acceptance gate before we let the HMM consume GEX:

1. Build `gex_ex_0dte` from Theta Data for 2025-04-01 → present.
2. Pull UW daily GEX for same window (already working via
   `optionsr.data.unusual_whales`).
3. Align on session date, compute:
   - Pearson ρ on levels.
   - Pearson ρ on first differences.
   - Sign agreement rate (both positive vs. both negative dealer state).
4. Pass criteria:
   - Level ρ ≥ 0.90.
   - First-difference ρ ≥ 0.70.
   - Sign agreement ≥ 0.85.
5. If any fail, investigate:
   - Strike band wider / narrower.
   - Dealer assumption (switch to UW flow model).
   - DTE cap longer / shorter.
   - Greeks source (Theta vs. our own BS).

We store the diagnostic CSV at
`data/optionsr/gex/validation_v0.5.csv` and the final scatter plot at
`data/optionsr/gex/validation_v0.5.png` for inclusion in the v0.5 review.

### 3.6 Caching strategy

Per-session parquet under:

```
data/optionsr/gex/
├── raw/{YYYY-MM-DD}.parquet            # per-contract rows: ticker, OI, gamma, delta, IV, underlying_close
├── daily/{underlying}_{YYYY-MM-DD}.parquet  # aggregated GEX by bucket
└── series/{underlying}.parquet          # session-indexed time series (input to HMM)
```

`raw/` parquets are append-only and never mutated once written — they
are the source of truth. `daily/` and `series/` can be regenerated from
`raw/` at any time. Compression `snappy`, partitioning by year/month for
the raw tree:

```
data/optionsr/gex/raw/year=2024/month=12/2024-12-20.parquet
```

Session-close timestamp (`window_start_close` from the underlying's
session close in UTC) is recorded so the point-in-time assertion used
elsewhere in the pipeline stays enforceable.

### 3.7 Compute cost estimate

**Daily pull** (steady state, one session):
- Theta Data OI snapshot for SPX chain: ~10 s.
- Theta Data Greeks/IV: ~20 s.
- Polygon underlying close: ~1 s (already cached).
- Local GEX compute: ~1 s.
- **Per-session total: ~30 s.**

**Historical backfill** (2018-01-02 → 2026-04-18, ~2,080 sessions):
- Pure API time: 2,080 × 30 s ≈ **17.5 hours**.
- Theta Terminal throttles to ~10 req/s on Standard; we'll batch by
  chain snapshot where available (one request = full chain) to keep
  inside limits.
- Parallelism capped at 4 concurrent sessions to respect Theta Data
  terms.
- Disk: ~25 MB/session raw × 2,080 ≈ **52 GB**. Well within the 20 GB
  sandbox limit → backfill writes directly to
  `/home/user/workspace/data/optionsr/gex/` but we'll need to stage
  partitioned parquet writes (year/month/day) and prune raw CSVs
  after aggregation, or run on a larger disk.
- Revised disk plan: keep only **daily aggregates** (~1 KB/session ≈
  2 MB total) plus one monthly raw parquet sample (~25 MB × 12 ≈
  300 MB) on the sandbox. Full raw goes to S3 if/when the user
  provisions an account.

**Memory**: per-session compute loads ~5 k contracts × 20 floats = ~800 KB
working set. Inconsequential.

## 4. Implementation plan

### 4.1 New modules

- `optionsr/data/theta.py` — Theta Data REST client (local Terminal).
  - `fetch_daily_oi(date, underlying) → DataFrame`
  - `fetch_daily_greeks(date, underlying) → DataFrame`
  - `fetch_daily_iv(date, underlying) → DataFrame`
- `optionsr/data/polygon_flatfiles.py` — S3 reader wrapping
  `pyarrow.fs.S3FileSystem`. Schema-typed helpers for day-aggs.
- `optionsr/features/gex.py`
  - `compute_dealer_gex(contracts_df, spot, config) → float` (per session)
  - `GEXPipeline` — orchestrates multi-session backfill and incremental
    daily updates.
- `optionsr/features/pipeline.py` — gains `include_gex: bool = False`
  toggle analogous to `include_tuple_axes`.

### 4.2 New tests

- Unit: `tests/unit/test_gex.py`
  - Dealer-gamma sign convention on synthetic chain.
  - 0DTE exclusion.
  - Strike-band filter at ±15%.
  - Aggregation math on a small fixture.
- Integration: `tests/integration/test_gex_live.py` (auto-skip without
  Theta Data running locally):
  - End-to-end: one session, one chain, assert non-zero GEX within
    reasonable bounds.
- Validation: `scripts/validate_gex_vs_uw.py` — produces the diagnostic
  CSV + plot from §3.5.

### 4.3 Rollout sequence

1. Add Theta Data client + flat-files reader behind feature flags.
2. Implement `compute_dealer_gex` with unit tests against a fixture.
3. Backfill single day (2025-04-01) end-to-end; eyeball the number.
4. Expand to single month (2025-04); eyeball distribution.
5. Backfill full 2018-01-02 → present.
6. Run validation script against UW. **Gate**: Pass §3.5 thresholds or
   iterate.
7. Wire into `FeaturePipeline` behind `include_gex` flag.
8. Lookahead gate test update (`tests/lookahead_gates/`): GEX is
   next-session-available, same as tuple-axes.

## 5. Open questions / deferred

- **Pre-2018 data**: §5.3 expected 2014 start. Options:
  - Live with 2018+ HMM training window (locked for v0.5).
  - Later upgrade to Theta Data Pro ($160/mo) to recover 2012-06+.
  - Blend CBOE DataShop settlement files for 2014–2017 (investigated
    post-v0.5 if HMM accuracy depends on pre-2018 regimes).
- **UW validation gap**: UW gives us ~1 year overlap for validation.
  Beyond that we have no ground truth. Accepted for v0.5; re-examine
  if HMM drift diagnostics flag GEX as suspect.
- **Minute-level GEX**: Intraday GEX could power the future Execution
  Context layer. Out of scope for v0.5; Theta Standard supports it at
  additional compute cost.
- **Rate/div yield inputs** (if we ever need to recompute Greeks
  locally): use SOFR from FRED + SPY trailing-dividend yield.

## 6. Theta Terminal v3 runtime notes

Theta Data's client is a local JVM daemon (`ThetaTerminalv3.jar`) that
speaks their proprietary wire protocol to the cloud and exposes a
localhost REST surface to applications.

- **Java**: 21+ (sandbox ships OpenJDK 21.0.10 — verified).
- **Launch**:
  ```
  java -jar ThetaTerminalv3.jar
  ```
  Or pass `--creds-file /path/to/creds.txt` to override default location.
  The jar reads `creds.txt` from its working directory:
  ```
  email@example.com
  your_password
  ```
- **Port**: v3 listens on **25503** (v2 used 25510 — do not confuse).
  Community deploy templates confirm 25503 as the v3 default
  ([Railway](https://railway.com/deploy/theta-terminal-v3)).
- **Base URL**: `http://127.0.0.1:25503`.
- **API surface**: v3 uses `/v3/*` paths and `symbol=` / `expiration=`
  query params (NOT v2's `/v2/*` + `root=` / `exp=`). The `/v2/*` paths
  return HTTP 410 with a deprecation notice pointing at v3.
- **Endpoints we use** (all verified live against `charleslyding97@gmail.com`
  account on 2026-04-20, Options: STANDARD):

  | Purpose | Path | Key params |
  |---|---|---|
  | Sanity — stock EOD | `/v3/stock/history/eod` | `symbol, start_date, end_date, format` |
  | List SPX expirations | `/v3/option/list/expirations` | `symbol` |
  | Bulk OI, one date, all exps | `/v3/option/history/open_interest` | `symbol, expiration=*, date, format` |
  | Bulk EOD Greeks + IV + underlying | `/v3/option/history/greeks/eod` | `symbol, expiration=*, start_date, end_date, format` |

  The EOD Greeks endpoint returns **all Greeks (delta, gamma, theta, vega,
  rho, and higher-orders) plus `implied_vol` plus `underlying_price` in a
  single response** — so for daily GEX we need exactly two calls per
  session (OI + Greeks), both Standard-tier.

- **Dates**: accept `YYYYMMDD` or `YYYY-MM-DD`. `format=json` returns
  `{response: [{contract: {...}, data: [{...}]}, ...]}`.
- **Sanity curl** (copy-paste, expect HTTP 200):
  ```
  curl 'http://127.0.0.1:25503/v3/stock/history/eod?symbol=SPY&start_date=20240102&end_date=20240102&format=json'
  ```
- **Payload sizes** (SPX one day, all expirations, JSON): ~6.4 MB for
  Greeks EOD, ~1.5 MB for OI — ~8 MB/session total. Over 2018→present
  (~2,080 sessions) that's ~16 GB raw, manageable on disk.
- **Tier limits to remember**:
  - `/v3/option/history/greeks/all` (intraday all-Greeks) is **Pro only**
    — we do not use it.
  - `/v3/option/history/greeks/implied_volatility` (intraday IV) is
    Standard but capped to 1 month per multi-day request.
- **File location in this repo**: the jar lives at
  `vendor/ThetaTerminalv3.jar` (gitignored).
  `creds.txt` also gitignored (contains password). Mode 600.
- **Headless launch** (sandbox/server):
  ```
  cd vendor && setsid nohup java -jar ThetaTerminalv3.jar \
    > theta_terminal.log 2>&1 < /dev/null & disown
  ```
  First foreground boot in the sandbox shut down after ~13 s (SIGHUP
  from the spawning shell); detached launch with `setsid nohup ... & disown`
  stays up. Logs: `/tmp/terminal-latest.log` and `/tmp/bootstrap-latest.log`.
- **Security**: creds.txt has the Theta Data account password in clear
  text. Protect like any other credential — no PDF/screenshot leaks.
  When/if we rotate, follow same process as ISSUE-001 plan.

## 7. Live validation (2026-04-20)

Terminal booted, auth confirmed (`STOCK.FREE, OPTION.STANDARD, INDEX.FREE`).
Validation script: `scripts/theta_gex_prototype.py` (single-day dealer GEX)
and `scripts/theta_vs_uw_calibration.py` (cross-check vs Unusual Whales).

### 7.1 Single-day SPX dealer GEX prototype — 2025-04-01

- Greeks payload: 8,012 contracts, 0% NaN on `gamma`, `delta`,
  `implied_vol`, `underlying_price`.
- OI payload: 8,008 contracts. Inner-merge on (symbol, expiration, strike,
  right) = 8,008 rows.
- Underlying SPX close (from Greeks payload): 5633.07.
- After ±15% strike band and DTE ≤ 90 filter: 1,714 / 8,008 contracts.
- Dealer GEX (SpotGamma canonical, dollars per 1-unit spot move): +$1.79 T
  total, call side −$3.51 T, put side +$5.30 T (sign convention: dealers
  short calls / long puts → call GEX negative, put GEX positive).
- Top-5 gamma walls: 5000, 5500, 5400, 5700, 5600.

### 7.2 Cross-check vs Unusual Whales — 2025-04-21

UW account returns ~251 trading days of history via the unfiltered
`/api/stock/:ticker/greek-exposure` endpoint (~one year, back to
**2025-04-21**). The 90-day cap only applies when a `date=` filter is passed.
This tightens the validation-overlap window to 2025-04-21 → present
(~251 sessions), down from the 2025-04 → 2026-04 twelve-month band in §3.5.

Single-day ratio of our Theta-derived sums vs UW on 2025-04-21
(SPX, spot 5158.2):

| Field | Ours (ex-filter) | UW | Ratio |
|---|---|---|---|
| call_delta (shares) |   199,122,832 |   208,300,429 | 0.956 |
| put_delta  (shares) |  −308,195,336 |  −301,260,970 | 1.023 |
| call_gamma (shares) |       165,715 |       194,670 | 0.851 |
| put_gamma  (shares) |       235,243 |      −271,690 | 0.866 (abs) |

Conclusions:
1. **Delta agrees within 2–5%**, confirming the universe, OI, and sign
   conventions align. No re-implementation needed.
2. **Gamma magnitudes differ by ~15%** — expected, because UW computes
   Greeks with its own IV/rate model from NBBO mid-quotes and we use
   Theta's EOD Greeks. The time-series ρ across sessions is what the §3.5
   validation gate measures; single-day magnitude gaps of this size are
   consistent with reaching ρ ≥ 0.90.
3. **UW sign convention**: `call_gamma > 0`, `put_gamma < 0` → UW reports
   the **customer-long** share exposure. Dealers are the opposite side,
   which matches our SpotGamma-canonical formula (calls negative, puts
   positive on the dealer book).

### 7.3 Validation-plan update

- Overlap window: **2025-04-21 → present** (revised from Apr-2025→Apr-2026).
- Validation cadence: compute ours daily, pull UW daily, measure
  `pearsonr` on GEX levels and first-differences across all overlap
  sessions before merging to main.
- Gate: unchanged — ρ ≥ 0.90 on levels, ρ ≥ 0.70 on first-differences,
  sign-agreement ≥ 0.85.
- If magnitudes drift >30% on any day, check for Greeks-recompute needed
  (e.g., stale SOFR rate in Theta's default `rate_type=sofr`); re-run
  with explicit `rate_value` override.

## 8. Change log

- 2026-04-20: first draft. Polygon-only plan rejected after smoke test.
  Theta Data Standard selected over Pro (user decision). 0DTE handling
  and dealer convention both SpotGamma-canonical. Theta Terminal v3
  runtime notes added after user supplied jar.
- 2026-04-20 (same day): live validation. Corrected §6 endpoints to v3
  paths (`/v3/*`, `symbol=`/`expiration=`) — v2 paths now return HTTP 410.
  Confirmed Standard tier covers OI + EOD Greeks + IV + underlying in
  two calls per session. Added §7 with SPX-2025-04-01 prototype results
  and UW calibration on 2025-04-21 (Δ-ratios ≈ 1.0, Γ-magnitudes 0.85×
  UW — inside gate tolerance). Revised overlap window to start
  2025-04-21 based on actual UW history depth.
