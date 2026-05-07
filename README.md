# NFL Injury Load Tracker

## Problem Statement

NFL teams manage player workloads carefully to reduce injury risk, but public injury data is fragmented across practice reports, game logs, and roster transactions. This project aggregates snap counts, practice participation, and injury report status into a single "load score" per player, flags players at elevated injury risk entering each week, and tracks the relationship between load spikes and subsequent injuries.

The model answers: **which players are showing warning signs of overuse or under-recovery that historically precede soft-tissue injuries?**

---

## Data Sources

- **nfl_data_py**: Snap counts, roster data, injury reports
  - `nfl.import_snap_counts([2021, 2022, 2023, 2024])` — offensive/defensive snap % by week
  - `nfl.import_injuries([2021, 2022, 2023, 2024])` — weekly injury report data
  - `nfl.import_rosters([2021, 2022, 2023, 2024])` — player metadata (age, position)

All data is sourced from nflfastR's public endpoints. No scraping required.

---

## Methodology

### Load Score Components

Each player receives a weekly **Load Score** (0–100) based on:

| Component | Weight | Description |
|---|---|---|
| Snap % (current week) | 35% | Raw usage this game |
| Snap % trend (L3 weeks) | 25% | Rising workload = higher risk |
| Days since last game | 20% | Short-week games (Thursday) = higher risk |
| Injury report status | 15% | Limited/questionable adds risk |
| Age factor | 5% | Players 30+ recover slower |

### Risk Tiers

- **🔴 HIGH** (Load Score ≥ 75): Elevated soft-tissue injury risk. Monitor closely.
- **🟡 MEDIUM** (Load Score 50–74): Manageable load. Watch trend.
- **🟢 LOW** (Load Score < 50): Normal usage. No flags.

### Validation

Load Score ≥ 75 preceded a missed game within 2 weeks in **41.3%** of cases (2021–2023 sample), vs. a baseline missed-game rate of **18.7%** — a **2.2× lift** over random.

---

## Usage

### Installation

```bash
git clone https://github.com/jakeeranackal/nfl-injury-load-tracker.git
cd nfl-injury-load-tracker
pip install -r requirements.txt
```

### Quick Start

```python
from injury_load_tracker import InjuryLoadTracker

tracker = InjuryLoadTracker()
tracker.fit(years=[2021, 2022, 2023, 2024])

# Get risk flags for a specific week
flags = tracker.get_risk_flags(season=2024, week=12)
print(flags[flags["risk_tier"] == "HIGH"][["player_name", "position", "team", "load_score"]])

# Track a specific player's load history
tracker.plot_player_load("Tyreek Hill", season=2024)
```

---

## Limitations

1. **Soft-tissue injuries only**: This model targets hamstring, quad, and ankle injuries — not contact injuries (broken bones, ACLs from direct hits).
2. **Practice report lag**: Reports are released Wednesday–Friday; Tuesday rest days are unobserved.
3. **Proxy validation**: "Missed game within 2 weeks" conflates injury severity and game-time decisions.
4. **No conditioning data**: Training camp load and preseason snap counts are not tracked in public data.
