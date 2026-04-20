# OptionsR

Systematic options trading bot. Single-author, $10k account, IBKR-executed.

**Status:** v0 — Regime Agent feature pipeline + baseline classifier.
**Spec:** [`docs/RegimeAgent_Spec_v1.1.md`](docs/RegimeAgent_Spec_v1.1.md)

## What v0 contains

- **Feature pipeline** (`src/optionsr/features/`) — point-in-time, lookahead-safe extraction of SPX OHLC, VIX/VIX9D/VVIX, VIX futures term structure, ADX/RSI/SMA indicators.
- **Baseline regime classifier** (`src/optionsr/regime/baseline.py`) — deterministic 7-state ZNTH classifier (SPY vs 200-SMA, ADX(14), RSI(2)). No training. Ships alongside the HMM from day one.
- **Data clients** (`src/optionsr/data/`) — Polygon Options Advanced + Unusual Whales Advanced, credential loading via env var or AWS Secrets Manager.
- **Lookahead gates** (`tests/lookahead_gates/`) — CI-enforced one-bar delay test (§7.2 of the spec), the single highest-leverage check against future-info leakage.

## What v0 explicitly does NOT contain

- **HMM classifier** — next sprint. Tracked as build-order step 3. Optional install via `pip install -e '.[hmm]'`.
- **Tuple taxonomy** (vol_level / term_structure / trajectory / trend) — step 4.
- **Execution Context intraday service** — step 10.
- **Risk Agent**, **Signal Research Agent**, **Execution Agent**, **Orchestrator** — later.

This sequencing is deliberate. See [PLAN.md](PLAN.md) for rationale.

## Quickstart

```bash
# Install uv if you don't have it
pip install uv

# Clone and setup
git clone https://github.com/CharlesC63/OptionsR.git
cd OptionsR
uv sync --all-extras

# Configure credentials (never commit this file)
cp .env.example .env
# Edit .env with your Polygon + UW keys

# Run tests (including the lookahead gates — these must always pass)
uv run pytest

# Fit and cache features for a date range
uv run python -m optionsr.features.cli --start 2014-01-01 --end 2024-12-31

# Compute baseline regime for a session
uv run python -m optionsr.regime.baseline --date 2026-04-17
```

## Project structure

```
OptionsR/
├── src/optionsr/
│   ├── features/          # §5 feature pipeline
│   ├── regime/            # §5.4 baseline + future HMM
│   ├── data/              # Polygon + UW clients
│   ├── config/            # Pydantic settings + secrets
│   └── utils/
├── tests/
│   ├── unit/
│   ├── integration/       # Hits live APIs (opt-in)
│   └── lookahead_gates/   # CI-enforced no-future-info tests
├── docs/                  # Specs, plan, architecture
├── configs/               # YAML config defaults
└── scripts/               # One-off ops scripts
```

## Compaction-safe protocol

Per the OptionsR Redesign Plan, this repo follows the three-doc protocol so long
AI-assisted coding sessions survive context compaction:

- [`PLAN.md`](PLAN.md) — what we're building and why (rarely changes)
- [`PROGRESS.md`](PROGRESS.md) — what's done, what's next (updated each session)
- [`ISSUES.md`](ISSUES.md) — known bugs, open decisions, blockers

Start every session by reading these three files.

## Data sources

| Source | Tier | Purpose |
|---|---|---|
| Polygon | Options Advanced | SPX/SPY OHLC, VIX, VIX9D, VVIX, VIX futures, options chain |
| Unusual Whales | Advanced | Dealer GEX (`/gex`), options flow |
| IBKR | Live + Paper | Execution via `ib_async` (replaces dead `ib_insync`) |

ThetaData is **not** part of the OptionsR stack. Polygon Options Advanced subsumes its coverage.

## License

Proprietary. Personal use.
