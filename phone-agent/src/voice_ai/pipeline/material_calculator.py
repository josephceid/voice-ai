"""Deterministic material calculations from confirmed product specifications.

Two sources, deliberately separated:

- **Shopify supplies the measurements** (pipeline/shopify.py reads the
  `greenleaf.*` metafields: length_mm, width_mm, coverage_m2_per_board,
  boards_per_pallet, price_unit). Per-product, exact, curated by the team
  in Shopify Admin.
- **The knowledge base supplies the calculation**, transcribed into
  QUOTE_RULES below with the `master_kb.txt` heading each rule comes from.

The rules are NOT looked up by vector retrieval at quote time, and that is
a measured decision rather than a shortcut. Retrieval was tested directly
against the live knowledge base for exactly this: half the rule-targeted
queries returned no rule-shaped text at all, and every passage that did
mixed ranges - a query for the 235mm board's rule surfaced PremiumBoard's
1.54 boards/m², and a query for the 4.8m board returned both
`CEILING(area / 0.72)` and `2 boards/m²` in one blob. Picking a number out
of that is the bug this module previously shipped: `extract_product_dimensions`
took the first `L x W` match whose length matched the title, which for the
standard 3.6m board was section 6.4's *wide* board (235mm), quoting 30
boards for 25m² where the rule gives 50. Prose is the wrong wire format
for a number a customer is charged against.

Which rule applies to a product is itself data, not inference: the
`greenleaf.quote_rule` metafield names it. Matching on dimensions alone
would be wrong - step boards are 3.6m x 145mm, identical to the standard
board, and `master_kb.txt` restricts the 2 boards/m² rule to the standard
board ONLY ("DO NOT APPLY 2 BOARDS/M2 TO OTHER RANGES").

A product with no rule, or an unrecognised one, is never quoted. That is
the knowledge base's own instruction for the ranges it has no verified
rate for, not a defensive default invented here.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class ProductSpecs:
    """The `greenleaf.*` metafields a quote depends on. Everything is
    optional because a product may simply not carry it yet - an absent
    field makes the quote refuse, it never makes it guess."""

    quote_rule: str | None = None
    length_mm: int | None = None
    width_mm: int | None = None
    coverage_m2_per_board: float | None = None
    boards_per_pallet: int | None = None
    # "board", "pallet" or "each". Absent means per-unit pricing, which is
    # what every product except the pallet-only 4.8m board uses.
    price_unit: str | None = None
    # The trim ranges that finish this board's exposed edges, by range name.
    # Data, not inference: the brief forbids carrying an installation rule
    # from one range to another without confirmation, so a board with none
    # recorded is never offered any.
    edge_trims: tuple[str, ...] = ()
    # The range that finishes this product's run, e.g. a balustrade kit's
    # "LeafRail Composite Balustrade End Post Kit". Same reasoning as
    # edge_trims: offered only when the product's own data names it.
    end_post: str | None = None
    # A link to this product's own installation instructions. Read, never
    # built: no guide URL exists in the catalogue until the team adds one.
    installation_guide_url: str | None = None


@dataclass
class MaterialQuantityResult:
    product: str
    area_m2: float | None
    verified: bool
    boards: int | None = None
    pallets: int | None = None
    coverage_note: str = ""
    lineal_m: float | None = None
    # What the rule measures ("area", "lineal", "runs" or "wall"), so a
    # caller can ask for the right measurement.
    measure: str = "area"
    # What one counted unit is called: board, trim, kit or panel.
    unit: str = "board"
    # Set when the rule is fine but the measurement it needs was not given -
    # a question to ask the customer, not a gap in the product data.
    missing_measure: str | None = None
    width_m: float | None = None
    height_m: float | None = None
    runs: int | None = None


@dataclass
class Measurements:
    """Everything the customer may have measured. Each rule reads only the
    one its `measure` names, so a figure given for a different product in
    the same conversation can never leak into this one's count."""

    area_m2: float | None = None
    lineal_m: float | None = None
    width_m: float | None = None
    height_m: float | None = None
    runs: int | None = None


@dataclass
class QuoteRule:
    """One calculation rule from master_kb.txt.

    `calculate` returns (count, note) or raises _RuleNotApplicable when
    the specs it needs are missing - so "the rule exists but this product
    lacks the numbers it needs" is refused exactly like "no rule exists",
    rather than falling through to a guess. It is only called once the
    measurement `measure` names is present.
    """

    name: str
    calculate: Callable[[Measurements, ProductSpecs], tuple[int, str]]
    # Quantity in whole pallets rather than boards - master_kb.txt's 4.8m
    # entry: "then convert to whole pallets".
    sells_by_pallet: bool = False
    # "area" (square metres), "lineal" (metres), "runs" (a count of
    # straight runs) or "wall" (width and height).
    measure: str = "area"
    unit: str = "board"
    # The question to ask when that measurement is missing.
    missing_note: str = "An area in square metres is needed before a quantity can be calculated."


class _RuleNotApplicable(Exception):
    pass


def _positive(value: float | None) -> float:
    # calculate_material_quantity has already refused a missing or
    # non-positive measurement; this only narrows the type.
    assert value is not None and value > 0
    return value


def _ceil_mm(metres: float, unit_mm: int) -> int:
    # Whole millimetres rather than float metres. No real input was found
    # that float division gets wrong at 0.5/1.5/2.2/3.6m, but a count a
    # customer is charged for should not rest on that.
    return -(-round(metres * 1000) // unit_mm)


def _standard_2_per_m2(m: Measurements, specs: ProductSpecs) -> tuple[int, str]:
    area_m2 = _positive(m.area_m2)
    # master_kb.txt, "STANDARD GREENLEAF GARDENS DECKING BUSINESS RULE":
    #   "Quick-quote rule: boards = CEILING(area_m² x 2)."
    #   "Treat 2 boards/m² as the business estimating/wastage allowance.
    #    DO NOT automatically add another 10%."
    # Deliberately NOT area / (length x width): 2 boards/m² already carries
    # the wastage allowance, so nominal area division under-quotes it (48
    # boards for 25m² against the rule's 50).
    boards = math.ceil(area_m2 * 2)
    return boards, (
        f"Greenleaf Gardens standard-board rule: {area_m2:g}m² x 2 boards/m² = {boards} boards "
        "(the 2 boards/m² rate is the estimating and wastage allowance)"
    )


def _manufacturer_rate(rate: float) -> Callable[[Measurements, ProductSpecs], tuple[int, str]]:
    """A branded range's own published boards-per-m² rate.

    Each rate is the manufacturer's bare coverage and explicitly EXCLUDES
    a cutting or wastage allowance - master_kb.txt 6.5: "before any
    project-specific extra cutting/waste allowance". That is the opposite
    of _standard_2_per_m2, whose 2/m² rate IS the Greenleaf Gardens estimating
    and wastage allowance, and it is easy to lose. The KB's own
    NON_STANDARD_WASTE_PERCENT is UNSET ("never invent one"), so the count
    is returned bare and the note says so rather than padding it.

    A factory rather than one function per range because the ranges differ
    only in the number; which number applies is still data, named by the
    product's quote_rule metafield, never inferred from dimensions.
    """

    def calculate(m: Measurements, specs: ProductSpecs) -> tuple[int, str]:
        area_m2 = _positive(m.area_m2)
        boards = math.ceil(area_m2 * rate)
        return boards, (
            f"PremiumBoard's own rate: {area_m2:g}m² x {rate:g} boards/m² = {boards} boards. "
            "This is the manufacturer's coverage rate and does not include a cutting or "
            "wastage allowance, which depends on the layout."
        )

    return calculate


def _coverage_then_pallets(m: Measurements, specs: ProductSpecs) -> tuple[int, str]:
    area_m2 = _positive(m.area_m2)
    # master_kb.txt, "DO NOT APPLY 2 BOARDS/M2 TO OTHER RANGES":
    #   "4.8m Greenleaf Gardens board: approx. 0.72m²/board and currently
    #    pallet-only at 98 boards/pallet. Theoretical boards =
    #    CEILING(area / 0.72), then convert to whole pallets."
    coverage = specs.coverage_m2_per_board
    if coverage is None or coverage <= 0:
        raise _RuleNotApplicable("coverage_m2_per_board is missing")
    boards = math.ceil(area_m2 / coverage)
    return boards, (
        f"{area_m2:g}m² / {coverage:g}m² per board = {boards} boards, "
        "then rounded up to whole pallets"
    )


def _lineal_trim(m: Measurements, specs: ProductSpecs) -> tuple[int, str]:
    lineal_m = _positive(m.lineal_m)
    # master_kb.txt, "6.7 Edge/bullnose/cladding trims":
    #   "For a simple straight lineal item:
    #    units = ceil(required_lineal_metres / trim_length_metres).
    #    Examples: 11m of 3.6m edge trim -> 4 trims. 8m of 2.2m bullnose
    #    -> 4 trims. Corners/mitres/multiple short pieces may increase needs."
    # and clad_trim_quote: "Keep different trim types separate. Allow for
    # mitres/cuts only when the layout is known rather than inventing a
    # standard waste percentage." So: no waste added, and the note says why
    # the count can still be short.
    length_mm = specs.length_mm
    if length_mm is None or length_mm <= 0:
        raise _RuleNotApplicable("length_mm is missing")
    trims = _ceil_mm(lineal_m, length_mm)
    return trims, (
        f"{lineal_m:g}m of edge / {length_mm / 1000:g}m per trim = {trims} trims. Corners, "
        "mitres and several short runs can need more; each trim type is counted separately."
    )


def _balustrade_kits(m: Measurements, specs: ProductSpecs) -> tuple[int, str]:
    # master_kb.txt 6.11: "Current kit length about 1.5m. First-pass
    # straight-run kit count: ceil(run_m / 1.5). The product information
    # says an end-post arrangement is required to complete the run. Do not
    # certify guarding/building-regulation compliance." and bal_quote:
    # "6m / 1.5m = 4 kits ... Corners, openings and cut sections must be
    # checked separately." The kit length is the product's own length_mm,
    # so a longer kit later is a data change, not a code one.
    run_m = _positive(m.lineal_m)
    length_mm = specs.length_mm
    if length_mm is None or length_mm <= 0:
        raise _RuleNotApplicable("length_mm is missing")
    kits = _ceil_mm(run_m, length_mm)
    return kits, (
        f"{run_m:g}m run / {length_mm / 1000:g}m per kit = {kits} "
        f"{'kit' if kits == 1 else 'kits'} for a straight run. An End Post Kit, sold "
        "separately, finishes each run; corners, openings and cut sections are checked "
        "separately. This is not a guarding or Building Regulations assessment."
    )


def _end_post_per_run(m: Measurements, specs: ProductSpecs) -> tuple[int, str]:
    # master_kb.txt bal_end_post: "an end post is required to complete a
    # balustrade run. The End Post Kit is separate. Corners and multiple
    # runs should be planned separately." Each balustrade kit carries its
    # own post, so a straight run needs exactly one more to close it.
    runs = m.runs
    assert runs is not None and runs > 0
    return runs, (
        f"One End Post Kit finishes each straight run: {runs} "
        f"{'run' if runs == 1 else 'runs'} = {runs} end post "
        f"{'kit' if runs == 1 else 'kits'}. Corners and openings are planned separately."
    )


def _panel_grid(m: Measurements, specs: ProductSpecs) -> tuple[int, str]:
    # master_kb.txt 6.13: "For 1m x 1m living-wall panels, a simple
    # no-offcut-reuse grid count is ceil(width/1) x ceil(height/1). For
    # 0.5m x 0.5m flower-wall panels: ceil(width/0.5) x ceil(height/0.5).
    # A cutting plan may reduce waste when offcuts are reusable." One rule
    # for both: the panel's own width_mm/length_mm metafields say which.
    # Across and up are rounded SEPARATELY (flower_wall_quote), which is
    # why an area alone can never be enough.
    width_m, height_m = _positive(m.width_m), _positive(m.height_m)
    panel_w, panel_h = specs.width_mm, specs.length_mm
    if not panel_w or not panel_h or panel_w <= 0 or panel_h <= 0:
        raise _RuleNotApplicable("the panel size (width_mm and length_mm) is missing")
    across, up = _ceil_mm(width_m, panel_w), _ceil_mm(height_m, panel_h)
    panels = across * up
    return panels, (
        f"{width_m:g}m wide / {panel_w / 1000:g}m = {across} across, {height_m:g}m high / "
        f"{panel_h / 1000:g}m = {up} up: {across} x {up} = {panels} panels, with no "
        "offcuts reused. A cutting plan can reduce this where offcuts are reusable."
    )


_TRIM_MISSING = (
    "This is sold by length: ask how many metres of exposed edge need this trim. "
    "One finish per edge - never both a bullnose and an edge trim on the same edge."
)

# Keyed by the exact `greenleaf.quote_rule` metafield value. A value not
# in here is treated as no rule at all - a product whose rule was renamed
# or mistyped must refuse, never silently fall back to another range's
# maths.
QUOTE_RULES: dict[str, QuoteRule] = {
    "standard_2_per_m2": QuoteRule("standard_2_per_m2", _standard_2_per_m2),
    # master_kb.txt 6.5, PremiumBoard Enhanced Grain 176mm.
    "premiumboard_1_54_per_m2": QuoteRule("premiumboard_1_54_per_m2", _manufacturer_rate(1.54)),
    # master_kb.txt 6.5a, PremiumBoard Weathered 200mm.
    "premiumboard_1_36_per_m2": QuoteRule("premiumboard_1_36_per_m2", _manufacturer_rate(1.36)),
    "coverage_then_pallets": QuoteRule(
        "coverage_then_pallets", _coverage_then_pallets, sells_by_pallet=True
    ),
    # master_kb.txt 6.7 - decking edge and bullnose trims, and cladding trims.
    "lineal_trim": QuoteRule(
        "lineal_trim", _lineal_trim, measure="lineal", unit="trim", missing_note=_TRIM_MISSING
    ),
    # master_kb.txt 6.11 and bal_end_post.
    "balustrade_kits": QuoteRule(
        "balustrade_kits",
        _balustrade_kits,
        measure="lineal",
        unit="kit",
        missing_note="Ask how many metres long the balustrade run is.",
    ),
    "end_post_per_run": QuoteRule(
        "end_post_per_run",
        _end_post_per_run,
        measure="runs",
        unit="kit",
        missing_note=(
            "Ask how many separate straight runs the balustrade has - one End Post Kit "
            "finishes each, so a single straight run needs one."
        ),
    ),
    # master_kb.txt 6.13, living and flower walls.
    "panel_grid": QuoteRule(
        "panel_grid",
        _panel_grid,
        measure="wall",
        unit="panel",
        missing_note=(
            "Ask for the wall's width and height in metres. Panels are counted across and up "
            "separately, so an area alone is not enough."
        ),
    ),
}

# The inputs each measure needs, in the tool's own parameter names - what
# a refusal reports as `needs`.
_MEASURE_INPUTS: dict[str, tuple[str, ...]] = {
    "area": ("area_m2",),
    "lineal": ("lineal_m",),
    "runs": ("runs",),
    "wall": ("width_m", "height_m"),
}

# Rules that exist purely to say "this product is not quoted by area", each
# carrying the reason the knowledge base gives. Kept distinct from an
# absent rule so the assistant can say something true and specific instead
# of a generic failure.
NON_AREA_RULES: dict[str, str] = {
    # master_kb.txt: "235mm wide Greenleaf Gardens board: no verified installed
    # boards/m² rule in this KB. Do not guess."
    "no_verified_rate": (
        "There is no verified installed coverage rate for this board, so a board count "
        "cannot be calculated. The team needs to confirm it."
    ),
    # master_kb.txt: "Calculate steps, picture-frame borders, bullnose/edge
    # trims and unusual features separately."
    "feature_priced_separately": (
        "Step boards and picture-frame borders are quoted separately from the deck area, not "
        "by square metres. The team works these out from the layout."
    ),
    # master_kb.txt: "Do not calculate clip packs until board/joist layout
    # is known."
    "not_area_based": (
        "This item is not quoted by area. Fixings and accessories depend on the board and "
        "joist layout, which the team confirms."
    ),
}

_NO_RULE_NOTE = (
    "No verified Greenleaf Gardens calculation rule is recorded for this product, so a "
    "quantity cannot be calculated. Do not estimate one from a similar product."
)


def calculate_material_quantity(
    product: str,
    area_m2: float | None,
    specs: ProductSpecs,
    lineal_m: float | None = None,
    width_m: float | None = None,
    height_m: float | None = None,
    runs: int | None = None,
) -> MaterialQuantityResult:
    """Apply the knowledge base's rule for this product's range.

    Never falls back to nominal area division: an unknown rule, a
    non-area-based product, or missing specs all return verified=False with
    a note explaining which, rather than a number nobody has verified.

    Each rule names the measurement it needs - square metres, metres of
    edge or run, a count of runs, or a wall's width and height - and only
    that one is used.
    """
    given = Measurements(
        area_m2=area_m2, lineal_m=lineal_m, width_m=width_m, height_m=height_m, runs=runs
    )

    def refused(
        note: str, rule: QuoteRule | None = None, missing_measure: str | None = None
    ) -> MaterialQuantityResult:
        return MaterialQuantityResult(
            product=product,
            area_m2=area_m2,
            lineal_m=lineal_m,
            width_m=width_m,
            height_m=height_m,
            runs=runs,
            verified=False,
            coverage_note=note,
            measure=rule.measure if rule else "area",
            unit=rule.unit if rule else "board",
            missing_measure=missing_measure,
        )

    rule_name = specs.quote_rule
    if rule_name in NON_AREA_RULES:
        return refused(NON_AREA_RULES[rule_name])

    rule = QUOTE_RULES.get(rule_name or "")
    if rule is None:
        return refused(_NO_RULE_NOTE)

    inputs = _MEASURE_INPUTS[rule.measure]
    missing = [key for key in inputs if not _is_positive(getattr(given, key))]
    if missing:
        return refused(rule.missing_note, rule, missing_measure=" and ".join(inputs))

    try:
        boards, note = rule.calculate(given, specs)
    except _RuleNotApplicable as exc:
        return refused(
            f"The '{rule.name}' rule applies to this product but {exc} on it, so a "
            "quantity cannot be calculated. The team needs to confirm the product data.",
            rule,
        )

    pallets = None
    if rule.sells_by_pallet:
        per_pallet = specs.boards_per_pallet
        if per_pallet is None or per_pallet <= 0:
            return refused(
                "This product is sold by the pallet but no pallet size is recorded for "
                "it, so a quantity cannot be calculated.",
                rule,
            )
        pallets = math.ceil(boards / per_pallet)
        note = f"{note}: {pallets} {'pallet' if pallets == 1 else 'pallets'} of {per_pallet}"

    return MaterialQuantityResult(
        product=product,
        area_m2=area_m2,
        lineal_m=lineal_m,
        width_m=width_m,
        height_m=height_m,
        runs=runs,
        verified=True,
        boards=boards,
        pallets=pallets,
        coverage_note=note,
        measure=rule.measure,
        unit=rule.unit,
    )


def _is_positive(value: float | int | None) -> bool:
    return value is not None and value > 0
