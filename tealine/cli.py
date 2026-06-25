"""Command-line interface for tealine.

Usage:
    tealine show <catalog.json>                          List all teas
    tealine suggest <catalog.json> [options]             Get recommendations
    tealine moods <catalog.json>                         List all mood tags
    tealine brew <tea_type> [--temp N] [--steep N]       Simulate brewing
    tealine analyze <sessions.json>                      Analyse session data
    tealine validate <catalog.json>                      Validate a catalog file
    tealine info <catalog.json>                          Show catalog info
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from typing import Any

from tealine.catalog import load_catalog, CatalogError, TeaCatalog
from tealine.engine import RecommendationEngine, BiasModel, time_to_slot
from tealine.brew import simulate_brew, recommend_brew_params
from tealine.sessions import load_sessions, analyze_sessions


# ------------------------------------------------------------------ #
# Formatting helpers (no external deps — pure stdlib)                 #
# ------------------------------------------------------------------ #

BROWN = "\033[38;5;130m"
GREEN = "\033[38;5;108m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"
YELLOW = "\033[38;5;179m"


def _bar(value: float, width: int = 20, fill: str = "█", empty: str = "░") -> str:
    """Render a simple ASCII bar chart."""
    filled = int(value * width)
    return fill * filled + empty * (width - filled)


def _fmt_temp(temp_c: float) -> str:
    """Format temperature with colour."""
    if temp_c >= 90:
        return f"{BOLD}{temp_c:.0f}°C{RESET}"
    elif temp_c >= 75:
        return f"{temp_c:.0f}°C"
    else:
        return f"{DIM}{temp_c:.0f}°C{RESET}"


def _fmt_score(score: float) -> str:
    """Format a recommendation score with bar."""
    return f"{_bar(score, 15)} {score:.3f}"


# ------------------------------------------------------------------ #
# Commands                                                            #
# ------------------------------------------------------------------ #

def cmd_show(args: argparse.Namespace) -> int:
    """List all teas in the catalog."""
    try:
        catalog = load_catalog(args.catalog)
    except CatalogError as e:
        print(f"{BOLD}Error:{RESET} {e}", file=sys.stderr)
        return 1

    print(f"\n{BROWN}{BOLD}{catalog.shop}{RESET} — {catalog.schema_version}")
    print(f"{DIM}{'─' * 50}{RESET}")
    print(f"  {len(catalog)} teas · {len(catalog.all_moods)} mood tags\n")

    for tea in catalog.teas:
        caffeine_tag = f"{YELLOW}☕{RESET}" if tea.caffeine else f"{DIM}◯{RESET}"
        print(f"  {caffeine_tag} {BOLD}{tea.name}{RESET}")
        print(f"     {DIM}Type:{RESET} {tea.type}  {DIM}Strength:{RESET} {tea.strength}")
        print(f"     {DIM}Brew:{RESET} {_fmt_temp(tea.temperature_c)} for "
              f"{int(tea.steep_seconds // 60)}m {int(tea.steep_seconds % 60)}s")
        print(f"     {DIM}Moods:{RESET} {', '.join(tea.mood_tags)}")
        print(f"     {DIM}Time:{RESET} {', '.join(tea.time_of_day)}")
        if tea.notes:
            print(f"     {DIM}Notes:{RESET} {tea.notes}")
        print()

    return 0


def cmd_suggest(args: argparse.Namespace) -> int:
    """Get tea recommendations."""
    try:
        catalog = load_catalog(args.catalog)
    except CatalogError as e:
        print(f"{BOLD}Error:{RESET} {e}", file=sys.stderr)
        return 1

    engine = RecommendationEngine(catalog)

    # Resolve time of day
    time_of_day = args.time
    if time_of_day is None and args.hour is not None:
        time_of_day = time_to_slot(args.hour)
    elif time_of_day is None:
        time_of_day = time_to_slot(datetime.now().hour)

    # Resolve caffeine
    caffeine: bool | None = None
    if args.caffeine:
        caffeine = True
    elif args.decaf:
        caffeine = False

    results = engine.recommend(
        mood=args.mood,
        time_of_day=time_of_day,
        caffeine=caffeine,
        limit=args.limit,
    )

    mood_str = args.mood or "(none specified)"
    print(f"\n{BROWN}{BOLD}Recommendation{RESET}")
    print(f"{DIM}{'─' * 50}{RESET}")
    print(f"  {DIM}Mood:{RESET} {mood_str}")
    print(f"  {DIM}Time:{RESET} {time_of_day}")
    if caffeine is not None:
        print(f"  {DIM}Caffeine:{RESET} {'yes' if caffeine else 'no'}")
    print()

    if not results:
        print(f"  {DIM}No matching teas found.{RESET}")
        return 0

    for i, result in enumerate(results, 1):
        medal = ["🥇", "🥈", "🥉"][i - 1] if i <= 3 else f" {i}."
        print(f"  {medal} {BOLD}{result.tea.name}{RESET} — {result.score:.3f}")
        print(f"     {_bar(result.score, 25)}")
        print(f"     {DIM}mood:{RESET} {result.mood_score:.3f}  "
              f"{DIM}time:{RESET} {result.time_score:.3f}  "
              f"{DIM}penalty:{RESET} -{result.bias_penalty:.3f}")
        print(f"     {DIM}Brew:{RESET} {_fmt_temp(result.tea.temperature_c)} for "
              f"{int(result.tea.steep_seconds // 60)}m {int(result.tea.steep_seconds % 60)}s")
        if result.tea.notes:
            print(f"     {DIM}{result.tea.notes}{RESET}")

        if args.explain:
            print()
            print(engine.explain(result))

        print()

    return 0


def cmd_moods(args: argparse.Namespace) -> int:
    """List all mood tags in the catalog."""
    try:
        catalog = load_catalog(args.catalog)
    except CatalogError as e:
        print(f"{BOLD}Error:{RESET} {e}", file=sys.stderr)
        return 1

    moods = catalog.all_moods
    print(f"\n{BROWN}{BOLD}Mood Tags{RESET} ({len(moods)} total)\n")
    for mood in moods:
        teas = catalog.by_mood(mood)
        tea_names = ", ".join(t.name for t in teas)
        print(f"  {BOLD}{mood:15s}{RESET} → {tea_names}")
    print()
    return 0


def cmd_brew(args: argparse.Namespace) -> int:
    """Simulate the brewing thermodynamics for a tea type."""
    tea_type = args.tea_type
    temp = args.temp
    steep = args.steep

    if args.recommend:
        result = recommend_brew_params(tea_type, target_extraction=args.target)
        print(f"\n{BROWN}{BOLD}Brewing Recommendation{RESET} for {tea_type}")
        print(f"{DIM}{'─' * 50}{RESET}")
        print(f"  {DIM}Recommended temp:{RESET} {result['recommended_temp_c']:.0f}°C")
        print(f"  {DIM}Recommended steep:{RESET} {result['recommended_steep_s']}s "
              f"({result['recommended_steep_s'] // 60}m {result['recommended_steep_s'] % 60}s)")
        print(f"  {DIM}Target extraction:{RESET} {result['target_extraction']*100:.0f}%")
        print(f"  {DIM}Achieved:{RESET} {result['achieved_extraction']*100:.1f}%")
        print(f"\n{DIM}{result['simulation']}{RESET}\n")
        return 0

    if temp is None:
        type_temps = {"green": 75, "black": 95, "oolong": 88, "herbal": 95, "rooibos": 98, "white": 80}
        temp = type_temps.get(tea_type.lower(), 95)

    if steep is None:
        steep = 300

    sim = simulate_brew(initial_temp_c=temp, steep_seconds=steep)

    print(f"\n{BROWN}{BOLD}Brewing Simulation{RESET} — {tea_type}")
    print(f"{DIM}{'─' * 50}{RESET}")
    print(f"  {sim.summary()}")
    print()

    # Print temperature curve (sampled)
    print(f"  {BOLD}Temperature curve{RESET}")
    print(f"  {DIM}{'Time':>6s}  {'Temp':>6s}  {'Bar':<30s}{RESET}")
    for t, temp_val in sim.temp_curve[::4]:  # every 20s
        bar_val = (temp_val - sim.ambient_temp_c) / (sim.initial_temp_c - sim.ambient_temp_c)
        bar_val = max(0.0, min(1.0, bar_val))
        mins = int(t // 60)
        secs = int(t % 60)
        print(f"  {mins:>2d}m{secs:02d}s  {temp_val:>5.1f}°C  {_bar(bar_val, 25, '▓', ' ')}")
    print()

    # Print extraction curve (sampled)
    print(f"  {BOLD}Extraction curve{RESET}")
    print(f"  {DIM}{'Time':>6s}  {'%':>6s}  {'Bar':<30s}{RESET}")
    for t, ext in sim.extraction_curve[::4]:
        mins = int(t // 60)
        secs = int(t % 60)
        print(f"  {mins:>2d}m{secs:02d}s  {ext*100:>5.1f}%  {_bar(ext, 25, '▓', ' ')}")
    print()

    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    """Analyse session data from a JSON file."""
    try:
        sessions = load_sessions(args.sessions)
    except Exception as e:
        print(f"{BOLD}Error:{RESET} {e}", file=sys.stderr)
        return 1

    report = analyze_sessions(sessions)
    print(f"\n{BROWN}{BOLD}Session Analysis{RESET}")
    print(f"{DIM}{'─' * 50}{RESET}")
    print(report.summary())
    print()
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate a catalog file."""
    try:
        catalog = load_catalog(args.catalog)
        print(f"{GREEN}✓ Valid{RESET} — {catalog.shop} ({catalog.schema_version}), "
              f"{len(catalog)} teas, {len(catalog.all_moods)} moods")
        return 0
    except CatalogError as e:
        print(f"{BOLD}✗ Invalid:{RESET} {e}", file=sys.stderr)
        return 1


def cmd_info(args: argparse.Namespace) -> int:
    """Show catalog info."""
    try:
        catalog = load_catalog(args.catalog)
    except CatalogError as e:
        print(f"{BOLD}Error:{RESET} {e}", file=sys.stderr)
        return 1

    print(f"\n{BROWN}{BOLD}Catalog Info{RESET}")
    print(f"{DIM}{'─' * 50}{RESET}")
    print(f"  Shop:           {catalog.shop}")
    print(f"  Schema version: {catalog.schema_version}")
    print(f"  Teas:           {len(catalog)}")
    print(f"  Mood tags:      {len(catalog.all_moods)}")
    print(f"  Time slots:     {', '.join(catalog.all_times)}")
    print(f"  Caffeinated:    {len(catalog.caffeinated())}")
    print(f"  Decaf:          {len(catalog.decaf())}")
    print()
    return 0


# ------------------------------------------------------------------ #
# Argument parsing                                                    #
# ------------------------------------------------------------------ #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tealine",
        description="A tea recommendation engine with mood vectors, bias correction, "
                    "and brewing thermodynamics. Born from a tea shop counter.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # show
    p_show = subparsers.add_parser("show", help="List all teas in a catalog")
    p_show.add_argument("catalog", help="Path to tea-recommendation.json")
    p_show.set_defaults(func=cmd_show)

    # suggest
    p_suggest = subparsers.add_parser("suggest", help="Get tea recommendations")
    p_suggest.add_argument("catalog", help="Path to tea-recommendation.json")
    p_suggest.add_argument("-m", "--mood", help="Mood description (free text)")
    p_suggest.add_argument("-t", "--time", choices=["morning", "afternoon", "evening", "night"],
                           help="Time of day")
    p_suggest.add_argument("--hour", type=int, help="Hour (0-23) to derive time of day")
    p_suggest.add_argument("--caffeine", action="store_true", help="Caffeinated teas only")
    p_suggest.add_argument("--decaf", action="store_true", help="Decaffeinated teas only")
    p_suggest.add_argument("-l", "--limit", type=int, default=3, help="Max results (default: 3)")
    p_suggest.add_argument("--explain", action="store_true", help="Show detailed explanation")
    p_suggest.set_defaults(func=cmd_suggest)

    # moods
    p_moods = subparsers.add_parser("moods", help="List all mood tags")
    p_moods.add_argument("catalog", help="Path to tea-recommendation.json")
    p_moods.set_defaults(func=cmd_moods)

    # brew
    p_brew = subparsers.add_parser("brew", help="Simulate brewing thermodynamics")
    p_brew.add_argument("tea_type", help="Type of tea (green, black, oolong, herbal, rooibos, white)")
    p_brew.add_argument("--temp", type=float, help="Initial water temperature (°C)")
    p_brew.add_argument("--steep", type=int, help="Steeping time (seconds)")
    p_brew.add_argument("--recommend", action="store_true",
                        help="Recommend optimal parameters for this tea type")
    p_brew.add_argument("--target", type=float, default=0.85,
                        help="Target extraction fraction for --recommend (default: 0.85)")
    p_brew.set_defaults(func=cmd_brew)

    # analyze
    p_analyze = subparsers.add_parser("analyze", help="Analyse session data")
    p_analyze.add_argument("sessions", help="Path to sessions JSON file")
    p_analyze.set_defaults(func=cmd_analyze)

    # validate
    p_validate = subparsers.add_parser("validate", help="Validate a catalog file")
    p_validate.add_argument("catalog", help="Path to tea-recommendation.json")
    p_validate.set_defaults(func=cmd_validate)

    # info
    p_info = subparsers.add_parser("info", help="Show catalog info")
    p_info.add_argument("catalog", help="Path to tea-recommendation.json")
    p_info.set_defaults(func=cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, "func"):
        parser.print_help()
        return 0

    return args.func(args)
