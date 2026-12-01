import math
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class ProductSpecs:
    quote_rule: str | None = None
    length_mm: int | None = None
    width_mm: int | None = None
    coverage_m2_per_board: float | None = None
    boards_per_pallet: int | None = None
    # "board", "pallet" or "each"; absent means per unit.
    price_unit: str | None = None
    edge_trims: tuple[str, ...] = ()
    end_post: str | None = None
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
    # "area", "lineal", "runs" or "wall"
    measure: str = "area"
    # board, trim, kit or panel
    unit: str = "board"
    # Set when the rule is fine but the customer hasn't given its measurement.
    missing_measure: str | None = None
    width_m: float | None = None
    height_m: float | None = None
    runs: int | None = None


@dataclass
class Measurements:
    area_m2: float | None = None
    lineal_m: float | None = None
    width_m: float | None = None
    height_m: float | None = None
    runs: int | None = None


@dataclass
class QuoteRule:
    name: str
    calculate: Callable[[Measurements, ProductSpecs], tuple[int, str]]
    sells_by_pallet: bool = False
    measure: str = "area"
    unit: str = "board"
    missing_note: str = "An area in square metres is needed before a quantity can be calculated."


class _RuleNotApplicable(Exception):
    pass


def _positive(value: float | None) -> float:
    assert value is not None and value > 0
    return value


def _ceil_mm(metres: float, unit_mm: int) -> int:
    return -(-round(metres * 1000) // unit_mm)


def _standard_2_per_m2(m: Measurements, specs: ProductSpecs) -> tuple[int, str]:
    # master_kb.txt: boards = CEILING(area x 2); the 2/m² rate IS the wastage
    # allowance, so never add another 10%.
    area_m2 = _positive(m.area_m2)
    boards = math.ceil(area_m2 * 2)
    return boards, (
        f"Greenleaf Gardens standard-board rule: {area_m2:g}m² x 2 boards/m² = {boards} boards "
        "(the 2 boards/m² rate is the estimating and wastage allowance)"
    )


def _manufacturer_rate(rate: float) -> Callable[[Measurements, ProductSpecs], tuple[int, str]]:
    # master_kb.txt 6.5: a manufacturer's bare rate, with no wastage allowance.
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
    # master_kb.txt: 4.8m board, CEILING(area / 0.72), then whole pallets.
    area_m2 = _positive(m.area_m2)
    coverage = specs.coverage_m2_per_board
    if coverage is None or coverage <= 0:
        raise _RuleNotApplicable("coverage_m2_per_board is missing")
    boards = math.ceil(area_m2 / coverage)
    return boards, (
        f"{area_m2:g}m² / {coverage:g}m² per board = {boards} boards, "
        "then rounded up to whole pallets"
    )


def _lineal_trim(m: Measurements, specs: ProductSpecs) -> tuple[int, str]:
    # master_kb.txt 6.7: units = ceil(lineal metres / trim length), no waste added.
    lineal_m = _positive(m.lineal_m)
    length_mm = specs.length_mm
    if length_mm is None or length_mm <= 0:
        raise _RuleNotApplicable("length_mm is missing")
    trims = _ceil_mm(lineal_m, length_mm)
    return trims, (
        f"{lineal_m:g}m of edge / {length_mm / 1000:g}m per trim = {trims} trims. Corners, "
        "mitres and several short runs can need more; each trim type is counted separately."
    )


def _balustrade_kits(m: Measurements, specs: ProductSpecs) -> tuple[int, str]:
    # master_kb.txt 6.11: kits = ceil(run / kit length) for a straight run.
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
    # master_kb.txt bal_end_post: one End Post Kit per straight run.
    runs = m.runs
    assert runs is not None and runs > 0
    return runs, (
        f"One End Post Kit finishes each straight run: {runs} "
        f"{'run' if runs == 1 else 'runs'} = {runs} end post "
        f"{'kit' if runs == 1 else 'kits'}. Corners and openings are planned separately."
    )


def _panel_grid(m: Measurements, specs: ProductSpecs) -> tuple[int, str]:
    # master_kb.txt 6.13: ceil(width / panel) x ceil(height / panel), rounded separately.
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

# Keyed by the product's greenleaf.quote_rule metafield. Anything not in
# here refuses rather than borrowing another range's maths.
QUOTE_RULES: dict[str, QuoteRule] = {
    "standard_2_per_m2": QuoteRule("standard_2_per_m2", _standard_2_per_m2),
    "premiumboard_1_54_per_m2": QuoteRule("premiumboard_1_54_per_m2", _manufacturer_rate(1.54)),
    "premiumboard_1_36_per_m2": QuoteRule("premiumboard_1_36_per_m2", _manufacturer_rate(1.36)),
    "coverage_then_pallets": QuoteRule(
        "coverage_then_pallets", _coverage_then_pallets, sells_by_pallet=True
    ),
    "lineal_trim": QuoteRule(
        "lineal_trim", _lineal_trim, measure="lineal", unit="trim", missing_note=_TRIM_MISSING
    ),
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

_MEASURE_INPUTS: dict[str, tuple[str, ...]] = {
    "area": ("area_m2",),
    "lineal": ("lineal_m",),
    "runs": ("runs",),
    "wall": ("width_m", "height_m"),
}

NON_AREA_RULES: dict[str, str] = {
    "no_verified_rate": (
        "There is no verified installed coverage rate for this board, so a board count "
        "cannot be calculated. The team needs to confirm it."
    ),
    "feature_priced_separately": (
        "Step boards and picture-frame borders are quoted separately from the deck area, not "
        "by square metres. The team works these out from the layout."
    ),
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
