from voice_ai.pipeline.material_calculator import (
    ProductSpecs,
    calculate_material_quantity,
)

_STANDARD = ProductSpecs(
    quote_rule="standard_2_per_m2", length_mm=3600, width_mm=145, price_unit="board"
)
_PALLET = ProductSpecs(
    quote_rule="coverage_then_pallets",
    length_mm=4800,
    width_mm=150,
    coverage_m2_per_board=0.72,
    boards_per_pallet=98,
    price_unit="pallet",
)


def test_standard_board_uses_the_knowledge_bases_two_per_square_metre_rule() -> None:
    result = calculate_material_quantity("3.6m Woodgrain Board", 25, _STANDARD)

    assert result.verified is True
    # master_kb.txt's rule is CEILING(area x 2), NOT area / (3.6 x 0.145),
    # which would give 48 - the 2/m² rate carries the wastage allowance.
    assert result.boards == 50
    assert result.pallets is None
    assert "2 boards/m²" in result.coverage_note


def test_standard_board_rounds_up() -> None:
    assert calculate_material_quantity("Board", 10.2, _STANDARD).boards == 21


def test_pallet_product_converts_boards_to_whole_pallets() -> None:
    result = calculate_material_quantity("4.8m Board", 25, _PALLET)

    assert result.verified is True
    assert result.boards == 35  # ceil(25 / 0.72)
    assert result.pallets == 1  # ceil(35 / 98)
    assert "1 pallet of 98" in result.coverage_note


def test_pallet_product_rounds_pallets_up_not_boards_down() -> None:
    result = calculate_material_quantity("4.8m Board", 100, _PALLET)

    assert result.boards == 139
    assert result.pallets == 2


def test_wide_board_refuses_because_the_knowledge_base_has_no_verified_rate() -> None:
    # master_kb.txt: "235mm wide Greenleaf Gardens board: no verified installed
    # boards/m² rule in this KB. Do not guess." The dimensions ARE known
    # here - refusing anyway is the point.
    specs = ProductSpecs(quote_rule="no_verified_rate", length_mm=3600, width_mm=235)

    result = calculate_material_quantity("Wide Decking Board", 25, specs)

    assert result.verified is False
    assert result.boards is None
    assert "no verified installed coverage rate" in result.coverage_note


def test_step_boards_and_trims_are_quoted_separately_from_the_deck_area() -> None:
    specs = ProductSpecs(quote_rule="feature_priced_separately", length_mm=3600, width_mm=145)

    result = calculate_material_quantity("Step Board", 25, specs)

    assert result.verified is False
    assert "quoted separately" in result.coverage_note


def test_step_board_is_not_given_the_standard_boards_rule_despite_identical_dimensions() -> None:
    # The real reason the rule is named by a metafield rather than inferred
    # from measurements: these specs are 3600 x 145, exactly the standard
    # board's, and master_kb.txt restricts 2 boards/m² to that board ONLY.
    step = ProductSpecs(quote_rule="feature_priced_separately", length_mm=3600, width_mm=145)

    assert calculate_material_quantity("Step Board", 25, step).boards is None
    assert calculate_material_quantity("Standard Board", 25, _STANDARD).boards == 50


def test_accessories_are_not_quoted_by_area() -> None:
    result = calculate_material_quantity(
        "T-Fixing Clips", 25, ProductSpecs(quote_rule="not_area_based")
    )

    assert result.verified is False
    assert "not quoted by area" in result.coverage_note


def test_a_product_with_no_rule_is_never_quoted() -> None:
    result = calculate_material_quantity(
        "Something New", 25, ProductSpecs(length_mm=3600, width_mm=145)
    )

    assert result.verified is False
    assert result.boards is None
    assert "No verified Greenleaf Gardens calculation rule" in result.coverage_note


def test_an_unrecognised_rule_name_is_never_quoted() -> None:
    # A renamed or mistyped metafield value must refuse, not fall through
    # to another range's maths.
    specs = ProductSpecs(quote_rule="standard_2_per_m2_v2", length_mm=3600, width_mm=145)

    assert calculate_material_quantity("Board", 25, specs).verified is False


def test_pallet_rule_refuses_when_its_own_specs_are_missing() -> None:
    no_coverage = ProductSpecs(quote_rule="coverage_then_pallets", boards_per_pallet=98)
    no_pallet_size = ProductSpecs(quote_rule="coverage_then_pallets", coverage_m2_per_board=0.72)

    assert calculate_material_quantity("Board", 25, no_coverage).verified is False
    assert calculate_material_quantity("Board", 25, no_pallet_size).verified is False


def test_a_missing_area_is_not_quoted() -> None:
    assert calculate_material_quantity("Board", 0, _STANDARD).verified is False


def test_premiumboard_uses_the_manufacturer_rate_not_the_greenleaf_one() -> None:
    # master_kb.txt 6.5: "20m² -> 30.8 -> 31 boards". The Greenleaf Gardens
    # 2/m² rule would give 40, and the KB heads its own section "DO NOT
    # APPLY 2 BOARDS/M2 TO OTHER RANGES".
    result = calculate_material_quantity(
        product="PremiumBoard Enhanced Grain Decking 3.6m - Antique Oak",
        area_m2=20,
        specs=ProductSpecs(quote_rule="premiumboard_1_54_per_m2"),
    )

    assert result.verified is True
    assert result.boards == 31
    assert result.pallets is None


def test_premiumboard_says_its_rate_excludes_wastage() -> None:
    # The one real difference from the standard board: 2/m² IS the
    # wastage allowance, 1.54 is the manufacturer's bare coverage and the
    # KB refuses to invent a percentage on top (NON_STANDARD_WASTE_PERCENT
    # = UNSET). A quote that implied otherwise would under-order.
    result = calculate_material_quantity(
        product="PremiumBoard Enhanced Grain Decking 3.6m - Jarrah",
        area_m2=35,
        specs=ProductSpecs(quote_rule="premiumboard_1_54_per_m2"),
    )

    assert result.boards == 54  # master_kb.txt 6.5's own worked example
    assert "does not include" in result.coverage_note


def test_premiumboard_weathered_uses_its_own_rate_not_enhanced_grains() -> None:
    # master_kb.txt 6.5a: 1.36 boards/m², 20m² -> 27.2 -> 28. Enhanced
    # Grain's 1.54 would give 31 - a different, narrower board.
    result = calculate_material_quantity(
        product="PremiumBoard Weathered 3.6m - Driftwood",
        area_m2=20,
        specs=ProductSpecs(quote_rule="premiumboard_1_36_per_m2"),
    )

    assert result.verified is True
    assert result.boards == 28
    assert "1.36" in result.coverage_note
    assert "does not include" in result.coverage_note


def test_an_exact_multiple_is_not_rounded_up_a_board_further() -> None:
    # 25 x 1.36 is exactly 34.0; ceil must not turn float noise into 35.
    result = calculate_material_quantity(
        product="PremiumBoard Weathered 3.6m - Vintage",
        area_m2=25,
        specs=ProductSpecs(quote_rule="premiumboard_1_36_per_m2"),
    )

    assert result.boards == 34


def _trim(length_mm: int | None = 3600) -> ProductSpecs:
    return ProductSpecs(quote_rule="lineal_trim", length_mm=length_mm)


def test_trims_use_the_knowledge_bases_own_worked_examples() -> None:
    # master_kb.txt 6.7: "11m of 3.6m edge trim -> 4 trims. 8m of 2.2m
    # bullnose -> 4 trims."
    edge = calculate_material_quantity("3.6m edge trim", None, _trim(3600), lineal_m=11)
    bullnose = calculate_material_quantity("2.2m bullnose", None, _trim(2200), lineal_m=8)

    assert (edge.verified, edge.boards, edge.measure) == (True, 4, "lineal")
    assert (bullnose.verified, bullnose.boards) == (True, 4)


def test_an_exact_length_is_not_rounded_up_a_trim_further() -> None:
    result = calculate_material_quantity("3.6m edge trim", None, _trim(3600), lineal_m=10.8)

    assert result.boards == 3


def test_a_trim_adds_no_invented_waste_and_says_why_it_may_be_short() -> None:
    # KB clad_trim_quote: "Allow for mitres/cuts only when the layout is
    # known rather than inventing a standard waste percentage."
    result = calculate_material_quantity("2.2m bullnose", None, _trim(2200), lineal_m=8)

    assert "Corners, mitres" in result.coverage_note
    assert "counted separately" in result.coverage_note


def test_a_trim_asked_by_area_asks_for_metres_of_edge_instead() -> None:
    result = calculate_material_quantity("3.6m edge trim", 25, _trim())

    assert result.verified is False
    assert result.missing_measure == "lineal_m"
    assert "metres of exposed edge" in result.coverage_note
    # The brief: "Do not automatically sell both an L trim and a bullnose
    # solution for the same edge."
    assert "never both" in result.coverage_note


def test_a_trim_without_its_length_refuses_rather_than_guessing() -> None:
    result = calculate_material_quantity("3.6m edge trim", None, _trim(None), lineal_m=11)

    assert result.verified is False
    assert "length_mm is missing" in result.coverage_note


def test_a_board_given_only_metres_of_edge_asks_for_the_area() -> None:
    result = calculate_material_quantity(
        "3.6m board", None, ProductSpecs(quote_rule="standard_2_per_m2"), lineal_m=11
    )

    assert result.missing_measure == "area_m2"


_BALUSTRADE = ProductSpecs(quote_rule="balustrade_kits", length_mm=1500)
_END_POST = ProductSpecs(quote_rule="end_post_per_run")
_LIVING_WALL = ProductSpecs(quote_rule="panel_grid", length_mm=1000, width_mm=1000)
_FLOWER_WALL = ProductSpecs(quote_rule="panel_grid", length_mm=500, width_mm=500)


def test_balustrade_uses_the_knowledge_bases_own_worked_example() -> None:
    # master_kb.txt bal_quote: "6m / 1.5m = 4 kits."
    result = calculate_material_quantity("Balustrade Kit", None, _BALUSTRADE, lineal_m=6)

    assert (result.verified, result.boards, result.unit) == (True, 4, "kit")


def test_balustrade_rounds_a_part_kit_up_and_says_the_end_post_is_separate() -> None:
    result = calculate_material_quantity("Balustrade Kit", None, _BALUSTRADE, lineal_m=7)

    assert result.boards == 5  # ceil(7 / 1.5)
    assert "End Post Kit" in result.coverage_note
    # master_kb.txt 6.11: "Do not certify guarding/building-regulation
    # compliance."
    assert "not a guarding or Building Regulations assessment" in result.coverage_note


def test_balustrade_asks_for_the_run_length_not_an_area() -> None:
    result = calculate_material_quantity("Balustrade Kit", 12, _BALUSTRADE)

    assert result.verified is False
    assert result.missing_measure == "lineal_m"
    assert "metres long" in result.coverage_note


def test_balustrade_without_its_kit_length_refuses() -> None:
    result = calculate_material_quantity(
        "Balustrade Kit", None, ProductSpecs(quote_rule="balustrade_kits"), lineal_m=6
    )

    assert result.verified is False
    assert "length_mm is missing" in result.coverage_note


def test_one_end_post_finishes_each_straight_run() -> None:
    one = calculate_material_quantity("End Post Kit", None, _END_POST, runs=1)
    two = calculate_material_quantity("End Post Kit", None, _END_POST, runs=2)

    assert (one.verified, one.boards, one.unit) == (True, 1, "kit")
    assert two.boards == 2


def test_an_end_post_is_not_counted_from_metres() -> None:
    # A run's length says nothing about how many runs there are.
    result = calculate_material_quantity("End Post Kit", None, _END_POST, lineal_m=6)

    assert result.missing_measure == "runs"


def test_living_wall_uses_the_knowledge_bases_own_worked_example() -> None:
    # master_kb.txt living_wall_quote: "3m x 2m rectangle, 3 x 2 = 6 panels."
    result = calculate_material_quantity(
        "Living Wall Panel", None, _LIVING_WALL, width_m=3, height_m=2
    )

    assert (result.verified, result.boards, result.unit) == (True, 6, "panel")


def test_flower_wall_uses_the_knowledge_bases_own_worked_example() -> None:
    # master_kb.txt flower_wall_quote: "2m x 2m ... 4 panels across x 4
    # high = 16 panels."
    result = calculate_material_quantity(
        "Flower Wall Panel", None, _FLOWER_WALL, width_m=2, height_m=2
    )

    assert result.boards == 16


def test_a_wall_rounds_across_and_up_separately() -> None:
    # 2.2m x 1.2m is 2.64m², which by area would be 11 flower panels; the
    # grid is ceil(4.4) x ceil(2.4) = 5 x 3 = 15, because a part-panel
    # column and a part-panel row each need whole panels.
    result = calculate_material_quantity(
        "Flower Wall Panel", None, _FLOWER_WALL, width_m=2.2, height_m=1.2
    )

    assert result.boards == 15
    assert "5 x 3" in result.coverage_note
    assert "cutting plan" in result.coverage_note


def test_a_wall_given_only_an_area_asks_for_width_and_height() -> None:
    result = calculate_material_quantity("Living Wall Panel", 6, _LIVING_WALL)

    assert result.verified is False
    assert result.missing_measure == "width_m and height_m"


def test_a_wall_given_only_one_side_still_asks_for_both() -> None:
    result = calculate_material_quantity("Living Wall Panel", None, _LIVING_WALL, width_m=3)

    assert result.missing_measure == "width_m and height_m"


def test_a_wall_panel_without_its_size_refuses_rather_than_assuming_one_metre() -> None:
    result = calculate_material_quantity(
        "Living Wall Panel", None, ProductSpecs(quote_rule="panel_grid"), width_m=3, height_m=2
    )

    assert result.verified is False
    assert "panel size" in result.coverage_note
