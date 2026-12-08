# Markus Football Intelligence — MVP v0.1

## Run locally
Open `index.html` in a modern browser. No build tools or installation are required.

## What works now
- Responsive phone and desktop layout
- Manual match and team-stat inputs
- Basic independent Poisson goal model
- 1X2, double chance, totals, BTTS and team-to-score probabilities
- Most likely scoreline
- Local prediction history using browser storage

## Important limitations
This is a working prototype, not a trained or validated forecasting model. It uses only the averages entered by the user. It does not yet fetch fixtures or statistics automatically, and it does not include injuries, lineups, xG, form weighting, league-specific calibration, odds/value checks, or a server-side database. The sample Hajer/Al Wehda values are placeholders and must be replaced with verified data.

## Publish online
Upload `index.html` to a static hosting service such as Netlify, Vercel, or GitHub Pages. For a public production product, add a backend API, secure data-provider integration, database, user accounts, data licensing, monitoring, and model validation before launch.

## Next development phase
Connect a licensed football-data API through a backend (never expose API keys in browser JavaScript), then add automated fixtures, team form, home/away splits, xG, injuries and lineups. Backtest predictions and calibrate probabilities by league before describing them as reliable.
