# Token Radar v2

A token launch radar that reads a sealed snapshot of every protocol DefiLlama tracks, ranks the protocols with no token yet by what their launch would be worth, and shows the steps to farm each one.

## What it does

- Reads `/input/snapshot.json` (758 protocols, 40 on the watchlist)
- Scores 226 rows (40 watchlist + 186 early pre-token) by implied value
- Each row carries a 6-step farm plan derived from its category, TVL, chains and age
- Dashboard: board view, protocol detail view, filtered search

## Model

The v2 model uses three moving parts:
- **Category weight** from watchlist composition (categories DefiLlama keeps at floor are more likely to issue tokens)
- **Sigmoid growth curve** that treats ±60% swings as noise and pays intermediate growth best
- **Curved maturity** that rewards survival in year one most, then flattens

## Run it

```bash
mkdir -p out
npx tsx main.ts --input /input/snapshot.json --output out
```

Requires Node.js 22.18+ and tsx.

## License

MIT

---

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/kaisardesa28/token-radar-01/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/kaisardesa28/token-radar-01/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
