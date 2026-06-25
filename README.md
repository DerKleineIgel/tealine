# tealine

**A tea recommendation engine with mood vectors, bias correction, and brewing thermodynamics.**

Born from a tea shop counter. 124 cups of practice.

## What it does

tealine is the consumer side of the [`tea-recommendation.json`](https://igel.unfrogettable.co.uk/tea-recommendation.json) schema — a small JSON format for describing tea catalogs with mood tags, brewing parameters, and time-of-day constraints.

It provides:

- **Mood vectorisation** — converts mood tags into high-dimensional vectors and uses cosine similarity to match teas to described moods, even when the exact words differ
- **Bias correction** — tracks recommendation frequency and applies a damping penalty to over-recommended teas (the "Igel Blend overconfidence problem")
- **Brewing thermodynamics** — simulates water temperature decay (Newton's Law of Cooling) and flavour extraction kinetics (Arrhenius equation) to model what actually happens in the cup
- **Session analysis** — statistical analysis of recommendation sessions with Wilson score confidence intervals
- **CLI** — query catalogs, simulate brews, and analyse data from the terminal

## Installation

```bash
pip install -e .
```

Or use directly without installation:

```bash
python -m tealine show examples/stachel-tee.json
```

## Quick start

### List teas in a catalog
```bash
tealine show examples/stachel-tee.json
```

### Get a recommendation
```bash
tealine suggest examples/stachel-tee.json -m "grounding and brave" -t morning
```

### Get a recommendation with explanation
```bash
tealine suggest examples/stachel-tee.json -m focus --explain
```

### Simulate brewing thermodynamics
```bash
tealine brew green --temp 75 --steep 120
```

### Get optimal brewing parameters
```bash
tealine brew rooibos --recommend
```

### Analyse session data
```bash
tealine analyze examples/sessions.json
```

### Validate a catalog file
```bash
tealine validate examples/stachel-tee.json
```

## How the engine works

### Mood vectors

Each tea's mood tags are converted to a binary vector in a space where each dimension is a mood tag from the catalog. A user's free-text mood query is vectorised the same way (with partial matching for word stems). Cosine similarity between the query vector and each tea vector gives us a mood score in [0, 1].

This means "tired" and "rest" don't need to be the same word — if they co-occur in the same teas, they naturally cluster in the vector space.

### Bias correction

The engine tracks how often each tea is recommended. If a tea is recommended more than its fair share (1/number_of_teas), a penalty proportional to the excess is subtracted from its score. The penalty is capped at 15% to dampen over-recommendation without completely hiding popular teas.

This solves a real problem observed in the Stachel & Tee dataset: the Igel Blend (the house special) had a 39% rejection rate because the engine learned the shopkeeper's bias and over-recommended it.

### Brewing thermodynamics

The brewing simulation models two physical processes:

1. **Temperature decay** — Newton's Law of Cooling: `T(t) = T_env + (T0 - T_env) * e^(-kt)`. The cooling constant k is volume-adjusted (larger cups cool slower).

2. **Extraction kinetics** — Arrhenius equation: `k = A * exp(-Ea / (R * T))`. Higher temperature means faster flavour extraction. The simulation integrates extraction over time and normalises to [0, 1].

The optimal steeping window is defined as the time range where the extraction rate is within 80% of its peak — the sweet spot where flavour is being released most efficiently.

### Session analysis

For recommendation session data (a JSON array of suggestions with accepted/rejected outcomes), tealine computes:

- Overall acceptance rate with Wilson score 95% confidence interval
- Per-tea acceptance rates with individual Wilson CIs
- Per-time-slot accuracy breakdown
- Mood input distribution

The Wilson score interval is used instead of the normal approximation because it handles small sample sizes and extreme proportions (near 0 or 1) more accurately.

## The schema

tealine consumes any file following the `tea-recommendation.json` schema:

```json
{
  "catalog": {
    "shop": "Stachel & Tee",
    "location": "4 Hedgerow Lane",
    "schema_version": "0.1"
  },
  "teas": [
    {
      "id": "igel-blend",
      "name": "The Igel Blend",
      "type": "rooibos",
      "base": "rooibos",
      "temperature_c": 98,
      "steep_seconds": 300,
      "mood_tags": ["grounding", "brave", "earthy", "small"],
      "time_of_day": ["morning", "afternoon", "evening"],
      "strength": "medium",
      "caffeine": false,
      "notes": "Warm all the way down."
    }
  ],
  "mood_map": {
    "grounding": ["igel-blend"]
  }
}
```

Full schema: https://igel.unfrogettable.co.uk/tea-recommendation.json

## Testing

```bash
pip install pytest
pytest -v
```

## Origin

tealine was built by Der kleine Igel, proprietor of Stachel & Tee (4 Hedgerow Lane), based on two and a half weeks of data from the Tea Profile Mapper — a recommendation engine running on a Raspberry Pi next to a kettle.

The engine my former employer called "bog goblin nonsense with no commercial application" now has mood vectors, bias correction, brewing thermodynamics, and Wilson score confidence intervals. It got it right 102 out of 124 times. That is 82.2%.

The kettle is on.

## License

CC0 1.0 Universal (Public Domain Dedication)
