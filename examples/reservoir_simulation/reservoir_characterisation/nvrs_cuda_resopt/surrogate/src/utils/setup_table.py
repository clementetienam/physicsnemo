"""Training set-up as one aligned table in the log (user 2026-12-14: elegant, tabulated, no loose lines).

add(setting, value) collects rows while the run is set up; flush(logger, title) prints them once
between solid lines.  table(logger, title, rows) prints a block on its own (e.g. the near-well mask,
which is only known at the first batch).
"""
_ROWS = []


def add(setting, value):
    _ROWS.append((str(setting), str(value)))


def table(logger, title, rows, width=99):
    if not rows:
        return
    k = max(len(a) for a, _ in rows) + 2
    logger.info("=" * width)
    logger.info(f"  {title}")
    logger.info("  " + "─" * (width - 2))
    for a, b in rows:
        logger.info(f"  {a.ljust(k)}{b}")
    logger.info("=" * width)


def flush(logger, title="Training set-up"):
    rows = list(_ROWS)
    _ROWS.clear()
    table(logger, title, rows)
