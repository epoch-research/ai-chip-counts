"""Shared utilities for chip volume estimation (NVIDIA and TPU)."""

import numpy as np
import pandas as pd
import squigglepy as sq
from datetime import datetime

from pipeline.chip_schema import canonical_chip

# Warn (not error) on invalid operations like NaN
np.seterr(invalid='raise')


# ===============================
# Core quarterly simulation logic
# ===============================
def estimate_chip_sales(quarters, versions, sample_revenue, sample_shares, sample_price, n_samples=5000):
    """
    Run Monte Carlo simulation to estimate chip volumes.

    Args:
        quarters: list of quarter identifiers (e.g., ['Q1_FY23', 'Q2_FY23', ...])
        versions: list of chip types (e.g., ['v3', 'v4', 'v5e', ...])
        sample_revenue: fn(quarter) -> float, samples or looks up total chip revenue in dollars for a quarter
        sample_shares: fn(quarter) -> dict, samples {version: share} for a quarter (should sum to 1)
        sample_price: fn(quarter, version) -> float, samples or looks up price for a chip type in a quarter
        n_samples: number of Monte Carlo samples

    Returns:
        Dictionary of {quarter: {version: [array of samples of chip unit counts]}}
        To find median, confidence intervals, etc you will need to take the percentiles of the result

    Note on cross-quarter correlations:
        The sampling functions are called independently for each quarter within each iteration.
        This means any parameters you want correlated across quarters (e.g., a single margin
        value affecting all quarters) will NOT be correlated by default. To preserve cross-quarter
        correlations, pre-sample those parameters outside this function and have your sampling
        functions reference them.

        
    """
    results = {quarter: {version: [] for version in versions} for quarter in quarters}

    for _ in range(n_samples):
        for quarter in quarters:
            revenue = sample_revenue(quarter)
            shares = sample_shares(quarter)

            for version in versions:
                share = shares.get(version, 0)
                if share > 0:
                    price = sample_price(quarter, version)
                    chips = (revenue * share) / price
                else:
                    chips = 0
                results[quarter][version].append(chips)

    return results


def estimate_cumulative_chip_sales(
    quarters,
    chip_types,
    sample_revenue,
    sample_shares,
    sample_base_price,
    get_deflation_factor=None,
    sample_revenue_uncertainty=None,
    price_correlation=None,
    base_price_distributions=None,
    quarter_price_distribution=None,
    adjust_units=None,
    n_samples=5000,
):
    """
    Run Monte Carlo simulation to estimate cumulative chip volumes with correlated parameters.

    Similar to estimate_chip_sales, but presamples certain parameters to correlate them
    across quarters. Use this when estimating cumulative totals where you want price
    uncertainty (and optionally revenue multiplier) to compound rather than average out.

    Args:
        quarters: list of quarter identifiers (e.g., ['Q1_2023', 'Q2_2023', ...])
        chip_types: list of chip types (e.g., ['alpha', 'beta', 'gamma', ...])
        sample_revenue: fn(quarter) -> float, samples total chip revenue in dollars for a quarter
        sample_shares: fn(quarter) -> dict, samples {chip: share} for a quarter (should sum to 1)
        sample_base_price: fn(chip) -> float, samples the BASE price for a chip type
            (i.e., the price when the chip was first introduced). Called once per chip;
            subsequent quarters use this base price scaled by get_deflation_factor.
        get_deflation_factor: fn(quarter, chip) -> float, returns price multiplier for a
            quarter relative to the base price. Should return 1.0 for the chip's first
            quarter and <1.0 for later quarters as prices decline. If None, no deflation.
        sample_revenue_uncertainty: fn() -> float, samples a multiplier for revenue uncertainty.
            Sampled once and applied to all quarters. Use this to model correlated uncertainty
            in revenue estimates (e.g., lambda: sq.to(0.9, 1.1) @ 1 if revenue could be 10% off
            in either direction, consistently across quarters). If None, no multiplier applied.
        price_correlation: float or correlation matrix, optional. If provided, applies rank
            correlation across chip types' base price samples using sq.correlate. A float
            (e.g. 0.6) sets uniform pairwise correlation; a matrix allows per-pair control.
            Requires base_price_distributions to be set. This widens aggregate confidence
            intervals by preventing independent price draws from canceling out.
        base_price_distributions: dict of {chip: squigglepy distribution}, optional.
            Required when price_correlation is set. Maps each chip type to its base price
            distribution (e.g. BASE_PRICES dict). Used with sq.correlate to generate
            correlated price samples directly from the distributions.
        quarter_price_distribution: fn(quarter, chip) -> squigglepy distribution, optional.
            The price distribution for a chip in one quarter. If given, each quarter's prices
            are drawn from it and reordered so every draw keeps the same rank as its base
            price: a high-price draw stays high in every quarter, but each quarter has its
            own spread. Replaces get_deflation_factor, which only rescales the base price
            and so gives every quarter the base distribution's spread.
        adjust_units: fn(quarter, chip, revenue, shares, price, units) -> np.array, optional.
            Called after each quarter's units are computed, with every argument an array of
            n_samples draws. Returns the adjusted units, e.g. to convert part of the revenue
            at a different price per unit. If None, units are used as computed.
        n_samples: number of Monte Carlo samples

    Returns:
        dict of {quarter: {chip: np.array of chip counts for that quarter}}
        Each array has n_samples elements representing the distribution of chips for that quarter.
        Use aggregate_by_chip_type() to get cumulative totals by chip.

    Note on correlations:
        - Prices are sampled once per chip type and reused (with deflation) across all quarters.
          This means if we sample a "high price world", that persists for the entire simulation.
        - If price_correlation is set, prices are also correlated across chip types, so a
          "high price world" for one chip tends to be high for others too.
        - Revenue uncertainty (if provided) is sampled once and applied to all quarters.
        - Revenue and production mix shares are sampled independently each quarter.
    """
    # === PRESAMPLE CORRELATED PARAMS ===

    # Prices: sample once per chip, with optional cross-chip correlation via sq.correlate
    if price_correlation is not None:
        if base_price_distributions is None:
            raise ValueError("base_price_distributions is required when price_correlation is set")
        dists = tuple(base_price_distributions[chip] for chip in chip_types)
        correlated_dists = sq.correlate(dists, price_correlation)
        base_price_samples = {
            chip: np.array(correlated_dists[i] @ n_samples)
            for i, chip in enumerate(chip_types)
        }
    else:
        base_price_samples = {
            chip: np.array([sample_base_price(chip) for _ in range(n_samples)])
            for chip in chip_types
        }

    # Each draw's rank within its chip's base prices, for matching quarter prices to it
    base_price_ranks = {chip: np.argsort(np.argsort(samples)) for chip, samples in base_price_samples.items()}

    # Revenue uncertainty (if provided)
    rev_multiplier = np.array([sample_revenue_uncertainty() for _ in range(n_samples)]) if sample_revenue_uncertainty else np.ones(n_samples)

    # === MAIN LOOP ===
    results = {quarter: {chip: np.zeros(n_samples) for chip in chip_types} for quarter in quarters}

    for quarter in quarters:
        # Sample revenue (uncorrelated) with uncertainty multiplier (correlated)
        revenue = np.array([sample_revenue(quarter) for _ in range(n_samples)]) * rev_multiplier

        # Sample shares (uncorrelated)
        shares_list = [sample_shares(quarter) for _ in range(n_samples)]

        for chip in chip_types:
            shares = np.nan_to_num(np.array([s.get(chip, 0) for s in shares_list]), nan=0.0)
            if quarter_price_distribution:
                quarter_prices = np.sort(quarter_price_distribution(quarter, chip) @ n_samples)
                price = quarter_prices[base_price_ranks[chip]]
            else:
                deflation = get_deflation_factor(quarter, chip) if get_deflation_factor else 1.0
                price = base_price_samples[chip] * deflation
            units = (revenue * shares) / price
            if adjust_units:
                units = adjust_units(quarter, chip, revenue, shares, price, units)
            results[quarter][chip] = units

    return results


def aggregate_by_chip_type(quarterly_results):
    """
    Aggregate quarterly chip results into cumulative totals by chip type.

    Args:
        quarterly_results: dict of {quarter: {chip: np.array of samples}}
                           Output from estimate_cumulative_chip_sales() or estimate_chip_sales()

    Returns:
        dict of {chip: np.array of cumulative chip counts across all quarters}
        Each array has n_samples elements representing the distribution of total chips.
    """
    quarters = list(quarterly_results.keys())
    chip_types = list(quarterly_results[quarters[0]].keys())
    n_samples = len(quarterly_results[quarters[0]][chip_types[0]])

    cumulative = {chip: np.zeros(n_samples) for chip in chip_types}
    for quarter in quarters:
        for chip in chip_types:
            cumulative[chip] += np.array(quarterly_results[quarter][chip])

    return cumulative


def normalize_shares(raw_shares):
    """Normalize share values to sum to 1."""
    total = sum(raw_shares.values())
    return {k: v / total for k, v in raw_shares.items()}


def get_percentiles(samples, percentiles=[5, 50, 95]):
    """Get percentile values from samples array."""
    return {p: np.percentile(samples, p) for p in percentiles}


def compute_h100_equivalents(chip_counts, chip_specs, h100_tops=1979):
    """
    Convert chip counts to H100 equivalents based on 8-bit TOPS.

    Args:
        chip_counts: dict of {version: count} or {version: array of samples}
        chip_specs: dict with 'tops' key for each version
        h100_tops: H100 8-bit TOPS (default 1979)

    Returns:
        dict of {version: h100_equivalent_count}
    """
    return {
        version: counts * (chip_specs[version]['tops'] / h100_tops)
        for version, counts in chip_counts.items()
    }


def samples_to_percentile_dict(samples, percentiles=[5, 50, 95]):
    """Convert samples array to dict with percentile keys."""
    return {f'p{p}': int(np.percentile(samples, p)) for p in percentiles}


def export_quarterly_by_version(results, chip_specs, output_path, n_samples, h100_tops=1979):
    """
    Export quarterly chip volumes by version to CSV.

    Args:
        results: dict of {quarter: {version: list of samples}}
        chip_specs: dict with specs for each version
        output_path: path for CSV output
        n_samples: number of samples per distribution
        h100_tops: H100 8-bit TOPS for equivalence calculation

    Returns:
        DataFrame with exported data
    """
    rows = []
    for quarter in results:
        for version in chip_specs:
            arr = np.array(results[quarter][version])
            if arr.sum() > 0:
                h100e_arr = arr * (chip_specs[version]['tops'] / h100_tops)
                rows.append({
                    'quarter': quarter,
                    'version': version,
                    'chips_p5': int(np.percentile(arr, 5)),
                    'chips_p50': int(np.percentile(arr, 50)),
                    'chips_p95': int(np.percentile(arr, 95)),
                    'h100e_p5': int(np.percentile(h100e_arr, 5)),
                    'h100e_p50': int(np.percentile(h100e_arr, 50)),
                    'h100e_p95': int(np.percentile(h100e_arr, 95)),
                })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return df


def print_cumulative_summary(cumulative, chip_specs, title="Cumulative Production"):
    """Print formatted summary of cumulative chip counts with percentiles."""
    print(f"\n{title}")
    print(f"{'Version':<6} {'p5':>12} {'p50':>12} {'p95':>12}")
    print("-" * 45)

    grand_total = None
    for version in chip_specs:
        arr = cumulative[version]
        if arr.sum() > 0:
            if grand_total is None:
                grand_total = np.zeros_like(arr)
            grand_total += arr
            print(f"{version:<6} {int(np.percentile(arr, 5)):>12,} {int(np.percentile(arr, 50)):>12,} {int(np.percentile(arr, 95)):>12,}")

    if grand_total is not None:
        print("-" * 45)
        print(f"{'TOTAL':<6} {int(np.percentile(grand_total, 5)):>12,} {int(np.percentile(grand_total, 50)):>12,} {int(np.percentile(grand_total, 95)):>12,}")


def format_thousands(n):
    """Format number as Xk (rounded to nearest thousand)."""
    return f"{round(n / 1000)}k"


def summarize_calendar_quarters(calendar_results, format_fn=format_thousands):
    """
    Create summary DataFrame from calendar quarter results (percentile dicts).

    Args:
        calendar_results: dict of {calendar_quarter: {version: {'p5': float, 'p50': float, 'p95': float}}}
                          Output from interpolate_to_calendar_quarters()
        format_fn: function to format numbers (default: format_thousands)

    Returns:
        DataFrame with Quarter, one column per chip type, and Total column.
        Each cell shows "median (p5 - p95)".
    """
    quarters = list(calendar_results.keys())
    versions = list(calendar_results[quarters[0]].keys())

    rows = []
    for quarter in quarters:
        row = {'Quarter': quarter}
        total_p5 = 0.0
        total_p50 = 0.0
        total_p95 = 0.0

        for version in versions:
            stats = calendar_results[quarter][version]
            total_p5 += stats['p5']
            total_p50 += stats['p50']
            total_p95 += stats['p95']

            if stats['p50'] > 0:
                p5 = format_fn(stats['p5'])
                p50 = format_fn(stats['p50'])
                p95 = format_fn(stats['p95'])
                row[version] = f"{p50} ({p5}-{p95})"
            else:
                row[version] = "-"

        # Add total column
        p5 = format_fn(total_p5)
        p50 = format_fn(total_p50)
        p95 = format_fn(total_p95)
        row['Total'] = f"{p50} ({p5}-{p95})"

        rows.append(row)

    # Order columns: Quarter, versions (in order), Total
    cols = ['Quarter'] + versions + ['Total']
    return pd.DataFrame(rows)[cols]


def summarize_quarterly_by_chip(results, format_fn=format_thousands):
    """
    Create summary DataFrame with each chip type as separate columns with 90% CI.

    Args:
        results: dict of {quarter: {chip_type: list of samples}}
                 Output from estimate_chip_sales()
        format_fn: function to format numbers (default: format_thousands)

    Returns:
        DataFrame with Quarter, one column per chip type, and Total column.
        Each cell shows "median (p5 - p95)".
    """
    # Infer quarters and chip types from results
    quarters = list(results.keys())
    chip_types = list(results[quarters[0]].keys())
    n_samples = len(results[quarters[0]][chip_types[0]])

    rows = []
    for quarter in quarters:
        row = {'Quarter': quarter}
        total = np.zeros(n_samples)

        for chip_type in chip_types:
            arr = np.array(results[quarter][chip_type])
            total += arr
            if arr.sum() > 0:
                p5 = format_fn(np.percentile(arr, 5))
                p50 = format_fn(np.percentile(arr, 50))
                p95 = format_fn(np.percentile(arr, 95))
                row[chip_type] = f"{p50} ({p5}-{p95})"
            else:
                row[chip_type] = "-"

        # Add total column
        p5 = format_fn(np.percentile(total, 5))
        p50 = format_fn(np.percentile(total, 50))
        p95 = format_fn(np.percentile(total, 95))
        row['Total'] = f"{p50} ({p5}-{p95})"

        rows.append(row)

    # Order columns: Quarter, chip types (in order), Total
    cols = ['Quarter'] + chip_types + ['Total']
    return pd.DataFrame(rows)[cols]


# ===============================
# Calendar quarter interpolation
# ===============================

def _get_calendar_quarter(date):
    """Return calendar quarter string like 'Q1 2024' for a given date."""
    month = date.month
    year = date.year
    if month <= 3:
        return f"Q1 {year}"
    elif month <= 6:
        return f"Q2 {year}"
    elif month <= 9:
        return f"Q3 {year}"
    else:
        return f"Q4 {year}"


def _get_calendar_quarter_bounds(cal_q):
    """Return (start_date, end_date) for a calendar quarter like 'Q1 2024'."""
    parts = cal_q.split()
    q_num = int(parts[0][1])
    year = int(parts[1])
    if q_num == 1:
        return datetime(year, 1, 1), datetime(year, 3, 31)
    elif q_num == 2:
        return datetime(year, 4, 1), datetime(year, 6, 30)
    elif q_num == 3:
        return datetime(year, 7, 1), datetime(year, 9, 30)
    else:
        return datetime(year, 10, 1), datetime(year, 12, 31)


def _days_overlap(start1, end1, start2, end2):
    """Calculate the number of overlapping days between two date ranges."""
    overlap_start = max(start1, start2)
    overlap_end = min(end1, end2)
    if overlap_start <= overlap_end:
        return (overlap_end - overlap_start).days + 1
    return 0


def summarize_sim_results(sim_results):
    """
    Compute median and 90% CI for each chip and each quarter from simulation results.

    Args:
        sim_results: dict of {quarter: {version: array of samples}}
                     Output from estimate_chip_sales()

    Returns:
        dict of {quarter: {version: {'p5': float, 'p50': float, 'p95': float}}}
        Values are not rounded.
    """
    quarters = list(sim_results.keys())
    versions = list(sim_results[quarters[0]].keys())

    summary = {}
    for quarter in quarters:
        summary[quarter] = {}
        for version in versions:
            arr = np.array(sim_results[quarter][version])
            summary[quarter][version] = {
                'p5': np.percentile(arr, 5),
                'p50': np.percentile(arr, 50),
                'p95': np.percentile(arr, 95),
            }
    return summary


def interpolate_to_calendar_quarters(sim_results, quarter_dates, verbose=True):
    """
    Interpolate fiscal quarter chip estimates to calendar quarters.

    First computes median and 90% CI for each chip/quarter, then interpolates
    to calendar quarters by taking weighted averages of these summary statistics
    based on the day overlap between fiscal and calendar quarters.

    Args:
        sim_results: dict of {quarter: {version: array of samples}}
                     Output from estimate_chip_sales()
        quarter_dates: dict of {quarter: (start_date, end_date)} where dates are
                       datetime objects or strings parseable by pd.to_datetime
        verbose: if True, print progress info

    Returns:
        dict of {calendar_quarter: {version: {'p5': float, 'p50': float, 'p95': float}}}
        Calendar quarters are named like 'Q1 2024', 'Q2 2024', etc.
    """
    # First summarize sim_results to get percentiles for each fiscal quarter
    fiscal_summary = summarize_sim_results(sim_results)

    # Parse quarter dates
    fiscal_quarters = []
    for quarter in sim_results.keys():
        start, end = quarter_dates[quarter]
        start = pd.to_datetime(start)
        end = pd.to_datetime(end)
        fiscal_quarters.append({
            'quarter': quarter,
            'start': start,
            'end': end,
            'days': (end - start).days + 1
        })

    # Get versions from first quarter
    versions = list(sim_results[fiscal_quarters[0]['quarter']].keys())

    # Determine the range of calendar quarters we need
    all_dates = []
    for fq in fiscal_quarters:
        all_dates.extend([fq['start'], fq['end']])
    min_date, max_date = min(all_dates), max(all_dates)

    # Generate all calendar quarters in the range
    calendar_quarters = []
    current = datetime(min_date.year, ((min_date.month - 1) // 3) * 3 + 1, 1)
    while current <= max_date:
        cal_q = _get_calendar_quarter(current)
        if cal_q not in calendar_quarters:
            calendar_quarters.append(cal_q)
        # Move to next quarter
        if current.month >= 10:
            current = datetime(current.year + 1, 1, 1)
        else:
            current = datetime(current.year, current.month + 3, 1)

    # Build intermediate mapping: calendar_quarter -> list of overlapping fiscal quarters
    # Each entry contains: fiscal_quarter name, days_overlap, pct_of_fiscal_quarter
    calendar_map = {}
    for cq in calendar_quarters:
        cq_start, cq_end = _get_calendar_quarter_bounds(cq)
        overlaps = []
        for fq in fiscal_quarters:
            days_overlap = _days_overlap(fq['start'], fq['end'], cq_start, cq_end)
            if days_overlap > 0:
                pct_of_fq = days_overlap / fq['days']
                overlaps.append({
                    'fiscal_quarter': fq['quarter'],
                    'days_overlap': days_overlap,
                    'pct_of_fiscal_quarter': pct_of_fq,
                })
        calendar_map[cq] = overlaps

    # Initialize results with percentile dicts
    calendar_results = {
        cq: {version: {'p5': 0.0, 'p50': 0.0, 'p95': 0.0} for version in versions}
        for cq in calendar_quarters
    }

    # Use calendar_map to compute weighted average of percentiles
    for cq, overlaps in calendar_map.items():
        for overlap in overlaps:
            fq_name = overlap['fiscal_quarter']
            fraction = overlap['pct_of_fiscal_quarter']
            for version in versions:
                fq_stats = fiscal_summary[fq_name][version]
                calendar_results[cq][version]['p5'] += fq_stats['p5'] * fraction
                calendar_results[cq][version]['p50'] += fq_stats['p50'] * fraction
                calendar_results[cq][version]['p95'] += fq_stats['p95'] * fraction

    return calendar_results


def interpolate_samples_to_calendar_quarters(quarterly_results, quarter_dates):
    """
    Interpolate fiscal quarter samples to calendar quarters (sample-based).

    Unlike interpolate_to_calendar_quarters which averages percentiles, this function
    preserves the full sample arrays by weighting each sample individually. This
    maintains correlations across chips and produces accurate confidence intervals.

    Args:
        quarterly_results: dict of {quarter: {chip: np.array of samples}}
                           Output from estimate_chip_sales() or estimate_cumulative_chip_sales()
        quarter_dates: dict of {quarter: (start_date, end_date)} where dates are
                       datetime objects or strings parseable by pd.to_datetime

    Returns:
        dict of {calendar_quarter: {chip: np.array of samples}}
        Calendar quarters are named like 'Q1 2024', 'Q2 2024', etc.
    """
    # Parse quarter dates
    fiscal_quarters = []
    for quarter in quarterly_results.keys():
        start, end = quarter_dates[quarter]
        start = pd.to_datetime(start)
        end = pd.to_datetime(end)
        fiscal_quarters.append({
            'quarter': quarter,
            'start': start,
            'end': end,
            'days': (end - start).days + 1
        })

    # Get chip types and n_samples from first quarter
    first_quarter = fiscal_quarters[0]['quarter']
    chip_types = list(quarterly_results[first_quarter].keys())
    n_samples = len(quarterly_results[first_quarter][chip_types[0]])

    # Determine the range of calendar quarters we need
    all_dates = []
    for fq in fiscal_quarters:
        all_dates.extend([fq['start'], fq['end']])
    min_date, max_date = min(all_dates), max(all_dates)

    # Generate all calendar quarters in the range
    calendar_quarters = []
    current = datetime(min_date.year, ((min_date.month - 1) // 3) * 3 + 1, 1)
    while current <= max_date:
        cal_q = _get_calendar_quarter(current)
        if cal_q not in calendar_quarters:
            calendar_quarters.append(cal_q)
        # Move to next quarter
        if current.month >= 10:
            current = datetime(current.year + 1, 1, 1)
        else:
            current = datetime(current.year, current.month + 3, 1)

    # Build overlap mapping: calendar_quarter -> [(fiscal_quarter, fraction), ...]
    calendar_map = {}
    for cq in calendar_quarters:
        cq_start, cq_end = _get_calendar_quarter_bounds(cq)
        overlaps = []
        for fq in fiscal_quarters:
            days_overlap = _days_overlap(fq['start'], fq['end'], cq_start, cq_end)
            if days_overlap > 0:
                pct_of_fq = days_overlap / fq['days']
                overlaps.append({
                    'fiscal_quarter': fq['quarter'],
                    'pct_of_fiscal_quarter': pct_of_fq,
                })
        calendar_map[cq] = overlaps

    # Initialize results with zero arrays
    calendar_results = {
        cq: {chip: np.zeros(n_samples) for chip in chip_types}
        for cq in calendar_quarters
    }

    # Interpolate: weight each sample by the overlap fraction
    for cq, overlaps in calendar_map.items():
        for overlap in overlaps:
            fq_name = overlap['fiscal_quarter']
            fraction = overlap['pct_of_fiscal_quarter']
            for chip in chip_types:
                calendar_results[cq][chip] += quarterly_results[fq_name][chip] * fraction

    return calendar_results


def compute_running_totals(quarterly_results):
    """
    Compute running totals from per-quarter results.

    Args:
        quarterly_results: dict of {quarter: {chip: np.array of samples}}

    Returns:
        dict of {quarter: {chip: np.array of cumulative samples up to and including that quarter}}
    """
    quarters = list(quarterly_results.keys())
    chip_types = list(quarterly_results[quarters[0]].keys())
    n_samples = len(quarterly_results[quarters[0]][chip_types[0]])

    running_totals = {}
    cumulative = {chip: np.zeros(n_samples) for chip in chip_types}

    for quarter in quarters:
        for chip in chip_types:
            cumulative[chip] = cumulative[chip] + quarterly_results[quarter][chip]
        running_totals[quarter] = {chip: cumulative[chip].copy() for chip in chip_types}

    return running_totals


def verify_calendar_quarter_interpolation(sim_results, calendar_results, quarter_dates, verbose=True):
    """
    Run sanity checks on calendar quarter interpolation.

    Args:
        sim_results: original fiscal quarter results (dict of {quarter: {version: array of samples}})
        calendar_results: interpolated calendar quarter results
                          (dict of {calendar_quarter: {version: {'p5': float, 'p50': float, 'p95': float}}})
        quarter_dates: dict of {quarter: (start_date, end_date)}
        verbose: if True, print detailed output

    Returns:
        True if all checks pass, False otherwise
    """
    all_passed = True
    versions = list(sim_results[list(sim_results.keys())[0]].keys())

    # Get fiscal summary for comparison
    fiscal_summary = summarize_sim_results(sim_results)

    # Parse fiscal quarters
    fiscal_quarters = []
    for quarter in sim_results.keys():
        start, end = quarter_dates[quarter]
        start = pd.to_datetime(start)
        end = pd.to_datetime(end)
        fiscal_quarters.append({
            'quarter': quarter,
            'start': start,
            'end': end,
            'days': (end - start).days + 1
        })

    # Check 1: Total median chips should approximately match
    if verbose:
        print("=== Check 1: Total median chips should approximately match ===")

    fiscal_total_p50 = {v: 0.0 for v in versions}
    calendar_total_p50 = {v: 0.0 for v in versions}

    for fq in fiscal_summary:
        for v in versions:
            fiscal_total_p50[v] += fiscal_summary[fq][v]['p50']

    for cq in calendar_results:
        for v in versions:
            calendar_total_p50[v] += calendar_results[cq][v]['p50']

    if verbose:
        print(f"{'Version':<6} {'Fiscal p50':>14} {'Calendar p50':>14} {'Diff':>12}")
        print("-" * 50)
    for v in versions:
        diff = abs(fiscal_total_p50[v] - calendar_total_p50[v])
        # Allow small relative difference due to weighted averaging of percentiles
        rel_diff = diff / max(fiscal_total_p50[v], 1) * 100
        passed = rel_diff < 5  # Allow up to 5% difference
        if not passed:
            all_passed = False
        if verbose:
            status = "✓" if passed else "✗"
            print(f"{v:<6} {fiscal_total_p50[v]:>14,.0f} {calendar_total_p50[v]:>14,.0f} {rel_diff:>11.1f}% {status}")

    # Check 2: Spot-check first fiscal quarter split
    if verbose:
        print("\n=== Check 2: Spot-check first fiscal quarter date split ===")
    fq = fiscal_quarters[0]
    if verbose:
        print(f"{fq['quarter']}: {fq['start'].date()} to {fq['end'].date()} ({fq['days']} days)")

    cq_first = _get_calendar_quarter(fq['start'])
    cq_second = _get_calendar_quarter(fq['end'])

    cq_first_start, cq_first_end = _get_calendar_quarter_bounds(cq_first)
    cq_second_start, cq_second_end = _get_calendar_quarter_bounds(cq_second)

    overlap_first = _days_overlap(fq['start'], fq['end'], cq_first_start, cq_first_end)
    overlap_second = _days_overlap(fq['start'], fq['end'], cq_second_start, cq_second_end)

    if verbose:
        print(f"Overlap with {cq_first}: {overlap_first} days ({overlap_first/fq['days']*100:.1f}%)")
        if cq_first != cq_second:
            print(f"Overlap with {cq_second}: {overlap_second} days ({overlap_second/fq['days']*100:.1f}%)")
        print(f"Total accounted: {overlap_first + overlap_second} days (should equal {fq['days']})")

    if overlap_first + overlap_second != fq['days']:
        all_passed = False

    # Check 3: Verify "pure" calendar quarters (first and last) - check that weighted avg matches
    if verbose:
        print("\n=== Check 3: Verify 'pure' calendar quarters (single fiscal quarter source) ===")

    # First calendar quarter: only from first fiscal quarter
    fq_first = fiscal_quarters[0]
    cq_first_name = _get_calendar_quarter(fq_first['start'])
    cq_first_start, cq_first_end = _get_calendar_quarter_bounds(cq_first_name)
    overlap_first = _days_overlap(fq_first['start'], fq_first['end'], cq_first_start, cq_first_end)
    fraction_first = overlap_first / fq_first['days']

    if verbose:
        print(f"{cq_first_name} receives {fraction_first*100:.1f}% of {fq_first['quarter']}")
        print(f"  {fq_first['quarter']} runs {fq_first['start'].date()} to {fq_first['end'].date()} ({fq_first['days']} days)")
        print(f"  {cq_first_name} runs {cq_first_start.date()} to {cq_first_end.date()}")
        print(f"  Overlap: {fq_first['start'].date()} to {cq_first_end.date()} = {overlap_first} days")
        print(f"\n{'Version':<6} {'FQ p50':>12} {'x':>3} {'frac':>6} {'=':>3} {'Expected':>12} {'Actual':>12} {'Match':>6}")
        print("-" * 65)

    for v in versions:
        fq_p50 = fiscal_summary[fq_first['quarter']][v]['p50']
        expected_p50 = fq_p50 * fraction_first
        actual_p50 = calendar_results[cq_first_name][v]['p50']
        match = abs(expected_p50 - actual_p50) < 0.01
        if not match:
            all_passed = False
        if verbose and fq_p50 > 0:
            print(f"{v:<6} {fq_p50:>12,.0f} {'x':>3} {fraction_first:>6.1%} {'=':>3} {expected_p50:>12,.0f} {actual_p50:>12,.0f} {'✓' if match else '✗':>6}")

    # Last calendar quarter: only from last fiscal quarter
    fq_last = fiscal_quarters[-1]
    cq_last_name = _get_calendar_quarter(fq_last['end'])
    cq_last_start, cq_last_end = _get_calendar_quarter_bounds(cq_last_name)
    overlap_last = _days_overlap(fq_last['start'], fq_last['end'], cq_last_start, cq_last_end)
    fraction_last = overlap_last / fq_last['days']

    if verbose:
        print(f"\n{cq_last_name} receives {fraction_last*100:.1f}% of {fq_last['quarter']}")
        print(f"  {fq_last['quarter']} runs {fq_last['start'].date()} to {fq_last['end'].date()} ({fq_last['days']} days)")
        print(f"  {cq_last_name} runs {cq_last_start.date()} to {cq_last_end.date()}")
        print(f"  Overlap: {cq_last_start.date()} to {fq_last['end'].date()} = {overlap_last} days")
        print(f"\n{'Version':<6} {'FQ p50':>12} {'x':>3} {'frac':>6} {'=':>3} {'Expected':>12} {'Actual':>12} {'Match':>6}")
        print("-" * 65)

    for v in versions:
        fq_p50 = fiscal_summary[fq_last['quarter']][v]['p50']
        expected_p50 = fq_p50 * fraction_last
        actual_p50 = calendar_results[cq_last_name][v]['p50']
        match = abs(expected_p50 - actual_p50) < 0.01
        if not match:
            all_passed = False
        if verbose and fq_p50 > 0:
            print(f"{v:<6} {fq_p50:>12,.0f} {'x':>3} {fraction_last:>6.1%} {'=':>3} {expected_p50:>12,.0f} {actual_p50:>12,.0f} {'✓' if match else '✗':>6}")

    # Check 4: Verify a middle calendar quarter is the correct blend of fiscal quarters
    if verbose:
        print("\n=== Check 4: Verify blended calendar quarter (random middle quarter) ===")

    # Pick a calendar quarter in the middle (not first or last)
    cal_quarter_list = list(calendar_results.keys())
    if len(cal_quarter_list) > 2:
        import random
        random.seed(42)
        middle_cq = random.choice(cal_quarter_list[1:-1])
    else:
        middle_cq = cal_quarter_list[0]

    cq_start, cq_end = _get_calendar_quarter_bounds(middle_cq)

    if verbose:
        print(f"Selected calendar quarter: {middle_cq}")
        print(f"  {middle_cq} runs {cq_start.date()} to {cq_end.date()}")
        print(f"\nContributing fiscal quarters:")

    # Find all fiscal quarters that contribute to this calendar quarter
    contributions = []
    for fq in fiscal_quarters:
        overlap = _days_overlap(fq['start'], fq['end'], cq_start, cq_end)
        if overlap > 0:
            fraction = overlap / fq['days']
            contributions.append({
                'fq': fq,
                'overlap': overlap,
                'fraction': fraction
            })
            if verbose:
                print(f"  {fq['quarter']}: {fq['start'].date()} to {fq['end'].date()} ({fq['days']} days)")
                print(f"    Overlap with {middle_cq}: {overlap} days")
                print(f"    Contribution: {overlap}/{fq['days']} = {fraction*100:.1f}% of {fq['quarter']}'s chips")

    # Compute expected values by summing contributions from each fiscal quarter
    if verbose:
        print(f"\nExpected {middle_cq} p50 = ", end="")
        contrib_strs = [f"{c['fraction']*100:.1f}% of {c['fq']['quarter']}" for c in contributions]
        print(" + ".join(contrib_strs))

        # Build dynamic header showing: Version | FQ1 p50 | x frac1 | + | FQ2 p50 | x frac2 | = | Sum | Actual | Match
        print(f"\n{'Version':<6}", end="")
        for i, c in enumerate(contributions):
            fq_name = c['fq']['quarter']
            if i > 0:
                print(f" {'':>3}", end="")  # spacing for '+'
            print(f" {fq_name + ' p50':>12} {'x':>3} {'frac':>6}", end="")
        print(f" {'=':>3} {'Sum':>10} {'Actual':>10} {'Match':>6}")
        print("-" * (6 + len(contributions) * 28 + 35))

    for v in versions:
        expected_p50 = 0.0
        row_data = []

        for c in contributions:
            fq_p50 = fiscal_summary[c['fq']['quarter']][v]['p50']
            contrib = fq_p50 * c['fraction']
            expected_p50 += contrib
            row_data.append({
                'fq_p50': fq_p50,
                'fraction': c['fraction'],
                'contrib': contrib,
            })

        actual_p50 = calendar_results[middle_cq][v]['p50']
        match = abs(expected_p50 - actual_p50) < 0.01
        if not match:
            all_passed = False

        # Only print if there's data for this version
        if verbose and (expected_p50 > 0 or actual_p50 > 0):
            row = f"{v:<6}"
            for i, rd in enumerate(row_data):
                if i > 0:
                    row += f" {'+':>3}"
                row += f" {rd['fq_p50']:>12,.0f} {'x':>3} {rd['fraction']:>6.1%}"
            status = '✓' if match else '✗'
            row += f" {'=':>3} {int(expected_p50):>10,} {int(actual_p50):>10,} {status:>6}"
            print(row)

    if verbose:
        print(f"\n{'All checks passed!' if all_passed else 'Some checks FAILED!'}")

    return all_passed


# ===============================
# Nvidia ownership CSV exports
# ===============================

def make_incomplete_note_fn(fiscal_first_start, fiscal_last_end, source_label='Nvidia'):
    """Create a function that checks if a calendar quarter has incomplete data coverage.

    Args:
        fiscal_first_start: Start date string of the first fiscal quarter (e.g. '2022-01-31' or '1/31/2022')
        fiscal_last_end: End date string of the last fiscal quarter
        source_label: Label for the data source (e.g. 'Nvidia', 'Broadcom')

    Returns:
        A function(cal_q_start, cal_q_end) -> str or None
    """
    import pandas as _pd
    first_dt = _pd.to_datetime(fiscal_first_start)
    last_dt = _pd.to_datetime(fiscal_last_end)
    first_str = f"{first_dt.month}/{first_dt.day}/{first_dt.year}"
    last_str = f"{last_dt.month}/{last_dt.day}/{last_dt.year}"

    def get_incomplete_note(cal_q_start, cal_q_end):
        cal_start_dt = _pd.to_datetime(cal_q_start, format='%m/%d/%Y')
        cal_end_dt = _pd.to_datetime(cal_q_end, format='%m/%d/%Y')
        starts_before = cal_start_dt < first_dt
        ends_after = cal_end_dt > last_dt
        if starts_before and ends_after:
            return f"Incomplete: based on {source_label} fiscal quarters {first_str} to {last_str}"
        elif starts_before:
            return f"Incomplete: based on {source_label} fiscal quarters beginning {first_str}"
        elif ends_after:
            return f"Incomplete: based on {source_label} fiscal quarters ending {last_str}"
        return None

    return get_incomplete_note


def _calendar_quarter_date_strings(cal_q):
    """Return (start_date, end_date) as M/D/YYYY strings for a calendar quarter like 'Q1 2024'."""
    parts = cal_q.split()
    q_num = int(parts[0][1])
    year = int(parts[1])
    starts = {1: f"1/1/{year}", 2: f"4/1/{year}", 3: f"7/1/{year}", 4: f"10/1/{year}"}
    ends = {1: f"3/31/{year}", 2: f"6/30/{year}", 3: f"9/30/{year}", 4: f"12/31/{year}"}
    return starts[q_num], ends[q_num]


def _h100e_total_samples(chip_samples, chip_specs, h100_tops):
    """Sum H100e across all chips for one quarter. chip_samples: {chip: np.array}."""
    total = None
    for chip, samples in chip_samples.items():
        if chip in chip_specs:
            h100e = samples * (chip_specs[chip]['tops'] / h100_tops)
            total = h100e if total is None else total + h100e
    return total


def _owner_unit_samples(owner, cq, chip, hyperscalers, owner_data, total_data):
    """Get unit samples for an owner/quarter/chip, computing 'Other' as total minus hyperscalers."""
    if owner == 'Other':
        hyperscaler_sum = sum(owner_data[c][cq][chip] for c in hyperscalers)
        return total_data[cq][chip] - hyperscaler_sum
    return owner_data[owner][cq][chip]


def _percentile_row(samples, prefix=''):
    """Extract p5/p50/p95 from samples into a dict with standard column names."""
    p5, p50, p95 = [int(np.percentile(samples, p)) for p in [5, 50, 95]]
    return {
        f'{prefix}Compute estimate in H100e (median)': None,  # placeholder, overwritten below
        f'{prefix}H100e (5th percentile)': None,
        f'{prefix}H100e (95th percentile)': None,
        f'{prefix}Number of Units': p50,
        f'{prefix}Number of Units (5th percentile)': p5,
        f'{prefix}Number of Units (95th percentile)': p95,
    }


def export_nvidia_owners_csvs(
    calendar_quarters, hyperscalers, all_owners, chip_types, chip_specs, h100_tops,
    hyperscaler_calendar_quarterly, hyperscaler_calendar_running,
    total_calendar_running, total_calendar_quarterly=None,
    output_dir='owners_csv_export',
    incomplete_note_fn=None,
):
    """
    Export ownership CSVs from calendar-quarter sample data.

    Writes:
      1. {output_dir}/nvidia_owners_quarters.csv — per-quarter flow by hyperscaler
      2. {output_dir}/nvidia_owners_cumulative_totals.csv — cumulative by hyperscaler
      3. {output_dir}/nvidia_owners_cumulative_by_chip.csv — cumulative by owner × chip
      4. {output_dir}/nvidia_owners_quarters_by_chip.csv — per-quarter flow by owner × chip
         (only written if total_calendar_quarterly is provided)

    Returns:
        (timelines_df, cumulative_df, cumulative_by_chip_df, timelines_by_chip_df)
        timelines_by_chip_df is None if total_calendar_quarterly is not provided.
    """
    from datetime import datetime as _dt
    timestamp = _dt.now().strftime("%m-%d-%Y %H:%M")

    def _base_row(name, owner, cq):
        start_date, end_date = _calendar_quarter_date_strings(cq)
        display_owner = owner.replace('China (official)', 'China')
        display_name = name.replace('China (official)', 'China')
        return {
            'Name': display_name,
            'Chip manufacturer': 'Nvidia',
            'Owner': display_owner,
            'Start date': start_date,
            'End date': end_date,
        }

    def _tail_cols(cq=None):
        notes = f'Estimates generated on: {timestamp}'
        if incomplete_note_fn is not None and cq is not None:
            start, end = _calendar_quarter_date_strings(cq)
            inc_note = incomplete_note_fn(start, end)
            if inc_note:
                notes = f'{inc_note}. {notes}'
        return {
            'Source / Link': '',
            'Notes': notes,
        }

    # --- 1. Per-quarter timelines (hyperscalers only, aggregated across chips) ---
    timeline_rows = []
    for cq in calendar_quarters:
        for company in hyperscalers:
            unit_samples = sum(
                hyperscaler_calendar_quarterly[company][cq][chip] for chip in chip_types
            )
            h100e_samples = _h100e_total_samples(
                hyperscaler_calendar_quarterly[company][cq], chip_specs, h100_tops
            )
            row = _base_row(f"{company} {cq}", company, cq)
            p5_h, p50_h, p95_h = [int(np.percentile(h100e_samples, p)) for p in [5, 50, 95]]
            p5_u, p50_u, p95_u = [int(np.percentile(unit_samples, p)) for p in [5, 50, 95]]
            # Total TDP in watts across all chip types
            tdp_w_samples = sum(
                hyperscaler_calendar_quarterly[company][cq][chip] * chip_specs[chip]['tdp']
                for chip in chip_types if chip in chip_specs
            )
            p5_t, p50_t, p95_t = [int(np.percentile(tdp_w_samples, p)) for p in [5, 50, 95]]
            row.update({
                'Compute estimate in H100e (median)': p50_h,
                'H100e (5th percentile)': p5_h,
                'H100e (95th percentile)': p95_h,
                'Number of Units': p50_u,
                'Number of Units (5th percentile)': p5_u,
                'Number of Units (95th percentile)': p95_u,
                'Total TDP (W)': p50_t,
                'Total TDP (W) (5th percentile)': p5_t,
                'Total TDP (W) (95th percentile)': p95_t,
            })
            row.update(_tail_cols(cq))
            timeline_rows.append(row)

    # --- 2. Cumulative totals (hyperscalers only, aggregated across chips) ---
    first_q_start, _ = _calendar_quarter_date_strings(calendar_quarters[0])
    cumulative_rows = []
    for cq in calendar_quarters:
        for company in hyperscalers:
            unit_samples = sum(
                hyperscaler_calendar_running[company][cq][chip] for chip in chip_types
            )
            h100e_samples = _h100e_total_samples(
                hyperscaler_calendar_running[company][cq], chip_specs, h100_tops
            )
            # Total power in MW across all chip types
            power_w_samples = sum(
                hyperscaler_calendar_running[company][cq][chip] * chip_specs[chip]['tdp']
                for chip in chip_types if chip in chip_specs
            )
            power_mw_samples = power_w_samples / 1e6
            row = _base_row(f"{company} cumulative Nvidia through {cq}", company, cq)
            row['Start date'] = first_q_start
            p5_h, p50_h, p95_h = [int(np.percentile(h100e_samples, p)) for p in [5, 50, 95]]
            p5_u, p50_u, p95_u = [int(np.percentile(unit_samples, p)) for p in [5, 50, 95]]
            p5_p, p50_p, p95_p = [round(np.percentile(power_mw_samples, p), 2) for p in [5, 50, 95]]
            p5_t, p50_t, p95_t = [int(np.percentile(power_w_samples, p)) for p in [5, 50, 95]]
            row.update({
                'Compute estimate in H100e (median)': p50_h,
                'H100e (5th percentile)': p5_h,
                'H100e (95th percentile)': p95_h,
                'Number of Units': p50_u,
                'Number of Units (5th percentile)': p5_u,
                'Number of Units (95th percentile)': p95_u,
                'Total TDP (W)': p50_t,
                'Total TDP (W) (5th percentile)': p5_t,
                'Total TDP (W) (95th percentile)': p95_t,
                'Power in MW (median)': p50_p,
                'Power in MW (5th percentile)': p5_p,
                'Power in MW (95th percentile)': p95_p,
            })
            # Check if this quarter has incomplete data coverage
            incomplete_flag = ''
            if incomplete_note_fn is not None:
                start_date, end_date = _calendar_quarter_date_strings(cq)
                inc_note = incomplete_note_fn(start_date, end_date)
                if inc_note:
                    incomplete_flag = 'checked'
            row['Incomplete'] = incomplete_flag
            row.update(_tail_cols(cq))
            cumulative_rows.append(row)

    # --- 3. Cumulative by chip type (all owners including 'Other') ---
    by_chip_rows = []
    for cq in calendar_quarters:
        for chip in chip_types:
            if chip not in chip_specs:
                continue
            h100e_mult = chip_specs[chip]['tops'] / h100_tops
            for owner in all_owners:
                unit_samples = _owner_unit_samples(
                    owner, cq, chip, hyperscalers,
                    hyperscaler_calendar_running, total_calendar_running,
                )
                p50_units = int(np.percentile(unit_samples, 50))
                if p50_units == 0:
                    continue
                h100e_samples = unit_samples * h100e_mult
                row = _base_row(f"{owner} {chip} cumulative through {cq}", owner, cq)
                row['Start date'] = first_q_start
                p5_h, p50_h, p95_h = [int(np.percentile(h100e_samples, p)) for p in [5, 50, 95]]
                p5_u, p50_u, p95_u = [int(np.percentile(unit_samples, p)) for p in [5, 50, 95]]
                tdp_w_samples = unit_samples * chip_specs[chip]['tdp']
                p5_t, p50_t, p95_t = [int(np.percentile(tdp_w_samples, p)) for p in [5, 50, 95]]
                # Check if this quarter has incomplete data coverage
                incomplete_flag = ''
                if incomplete_note_fn is not None:
                    start_date, end_date = _calendar_quarter_date_strings(cq)
                    inc_note = incomplete_note_fn(start_date, end_date)
                    if inc_note:
                        incomplete_flag = 'checked'
                row.update({
                    'Compute estimate in H100e (median)': p50_h,
                    'H100e (5th percentile)': p5_h,
                    'H100e (95th percentile)': p95_h,
                    'Number of Units': p50_u,
                    'Number of Units (5th percentile)': p5_u,
                    'Number of Units (95th percentile)': p95_u,
                    'Total TDP (W)': p50_t,
                    'Total TDP (W) (5th percentile)': p5_t,
                    'Total TDP (W) (95th percentile)': p95_t,
                })
                tail = _tail_cols(cq)
                # Insert Chip type and Incomplete before the trailing columns
                row['Chip type'] = canonical_chip(chip)
                row['Incomplete'] = incomplete_flag
                row.update(tail)
                by_chip_rows.append(row)

    # --- 4. Per-quarter timelines by chip type (all owners including 'Other') ---
    timelines_by_chip_df = None
    if total_calendar_quarterly is not None:
        timeline_by_chip_rows = []
        for cq in calendar_quarters:
            for chip in chip_types:
                if chip not in chip_specs:
                    continue
                h100e_mult = chip_specs[chip]['tops'] / h100_tops
                for owner in all_owners:
                    # Get per-quarter (flow) unit samples for this owner/chip
                    if owner == 'Other':
                        hyperscaler_sum = sum(
                            hyperscaler_calendar_quarterly[c][cq][chip] for c in hyperscalers
                        )
                        unit_samples = total_calendar_quarterly[cq][chip] - hyperscaler_sum
                    else:
                        unit_samples = hyperscaler_calendar_quarterly[owner][cq][chip]
                    p50_units = int(np.percentile(unit_samples, 50))
                    if p50_units == 0:
                        continue
                    h100e_samples = unit_samples * h100e_mult
                    row = _base_row(f"{owner} {chip} {cq}", owner, cq)
                    p5_h, p50_h, p95_h = [int(np.percentile(h100e_samples, p)) for p in [5, 50, 95]]
                    p5_u, p50_u, p95_u = [int(np.percentile(unit_samples, p)) for p in [5, 50, 95]]
                    tdp_w_samples = unit_samples * chip_specs[chip]['tdp']
                    p5_t, p50_t, p95_t = [int(np.percentile(tdp_w_samples, p)) for p in [5, 50, 95]]
                    row.update({
                        'Compute estimate in H100e (median)': p50_h,
                        'H100e (5th percentile)': p5_h,
                        'H100e (95th percentile)': p95_h,
                        'Number of Units': p50_u,
                        'Number of Units (5th percentile)': p5_u,
                        'Number of Units (95th percentile)': p95_u,
                        'Total TDP (W)': p50_t,
                        'Total TDP (W) (5th percentile)': p5_t,
                        'Total TDP (W) (95th percentile)': p95_t,
                    })
                    tail = _tail_cols(cq)
                    # Check if this quarter has incomplete data coverage
                    incomplete_flag = ''
                    if incomplete_note_fn is not None:
                        start_date, end_date = _calendar_quarter_date_strings(cq)
                        inc_note = incomplete_note_fn(start_date, end_date)
                        if inc_note:
                            incomplete_flag = 'checked'
                    row['Chip type'] = canonical_chip(chip)
                    row['Incomplete'] = incomplete_flag
                    row.update(tail)
                    timeline_by_chip_rows.append(row)
        timelines_by_chip_df = pd.DataFrame(timeline_by_chip_rows)

    # Write CSVs
    timelines_df = pd.DataFrame(timeline_rows)
    cumulative_df = pd.DataFrame(cumulative_rows)
    by_chip_df = pd.DataFrame(by_chip_rows)

    # Add exclusion info to Notes for "Other" rows
    _excluded = ', '.join(h.replace('China (official)', 'China') for h in hyperscalers)
    _other_note = f'Excludes {_excluded}'
    for df in [by_chip_df, timelines_by_chip_df]:
        if df is not None:
            mask = df['Owner'] == 'Other'
            df.loc[mask, 'Notes'] = df.loc[mask, 'Notes'].apply(
                lambda n: f'{_other_note}. {n}' if n else _other_note
            )

    timelines_df.to_csv(f'{output_dir}/nvidia_owners_quarters.csv', index=False)
    cumulative_df.to_csv(f'{output_dir}/nvidia_owners_cumulative_totals.csv', index=False)
    by_chip_df.to_csv(f'{output_dir}/nvidia_owners_cumulative_by_chip.csv', index=False)

    print(f"Exported {len(timelines_df)} rows to {output_dir}/nvidia_owners_quarters.csv")
    print(f"Exported {len(cumulative_df)} rows to {output_dir}/nvidia_owners_cumulative_totals.csv")
    print(f"Exported {len(by_chip_df)} rows to {output_dir}/nvidia_owners_cumulative_by_chip.csv")

    if timelines_by_chip_df is not None:
        timelines_by_chip_df.to_csv(f'{output_dir}/nvidia_owners_quarters_by_chip.csv', index=False)
        print(f"Exported {len(timelines_by_chip_df)} rows to {output_dir}/nvidia_owners_quarters_by_chip.csv")

    return timelines_df, cumulative_df, by_chip_df, timelines_by_chip_df
