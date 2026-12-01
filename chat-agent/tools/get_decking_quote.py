import json
import logging
import re

from strands import tool

from material_calculator import ProductSpecs, calculate_material_quantity
from products import ProductVariant, get_product_by_reference

logger = logging.getLogger(__name__)


@tool
def get_decking_quote(
    product: str,
    area_m2: float | None = None,
    lineal_m: float | None = None,
    runs: int | None = None,
    width_m: float | None = None,
    height_m: float | None = None,
    variant: str | None = None,
) -> str:
    """Calculate how many boards, pallets, trims, balustrade kits or wall panels are
    needed and their live total price, using Greenleaf Gardens' exact business rules
    (never estimate this yourself).

    Pass the measurement the product needs: area_m2 for boards, lineal_m for trims
    and balustrade runs, runs for end posts, width_m and height_m for wall panels -
    if the wrong one is given it says which it needs. Returns quote_available=false
    with a reason for any product with no verified rule, rather than guessing.

    Args:
        product: The exact product title the customer picked, copied character for
            character from get_product_price's result.
        area_m2: Area to cover in square metres - for boards.
        lineal_m: Length in metres - of edge for a trim, or of the run for balustrade.
        runs: How many separate straight balustrade runs - for end post kits.
        width_m: Wall width in metres - for living or flower wall panels.
        height_m: Wall height in metres - for living or flower wall panels.
        variant: The colour the customer chose, copied exactly from variant_options.
    """
    logger.info(
        "Quote requested for %r: area_m2=%s lineal_m=%s runs=%s width_m=%s height_m=%s "
        "variant=%s",
        product,
        area_m2,
        lineal_m,
        runs,
        width_m,
        height_m,
        variant,
    )
    try:
        result = get_product_by_reference(product)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Product lookup failed for quote: %s", product)
        return json.dumps({"quote_available": False, "error": f"lookup failed: {exc}"})
    if not result.found:
        logger.info("No exact catalogue match for %r", product)
        return json.dumps(
            {
                "quote_available": False,
                "error": "product not found",
                "reason": (
                    "That product did not match a catalogue title exactly. Call "
                    "get_product_price again and use one of the exact titles it "
                    "returns, character for character."
                ),
            }
        )

    product_title = result.product_title or product

    # The colour is pinned before any number, so the basket never gets the wrong one.
    chosen, variant_error = _pick_variant(result.variants, variant)
    if variant_error is not None:
        logger.info("Quote for %r needs a colour: %s", product_title, variant_error)
        reason = (
            f"{product_title} comes in more than one colour. Ask the customer which one "
            "they want and call this again with it."
            if variant_error == "variant_required"
            else (
                f"That is not one of the colours {product_title} comes in. Offer the list "
                "again and use one of them exactly as written."
            )
        )
        return json.dumps(
            {
                "quote_available": False,
                "product": product_title,
                "error": variant_error,
                "reason": reason,
                "variant_options": [v.title for v in result.variants],
            }
        )

    specs = result.specs or ProductSpecs()
    quantity = calculate_material_quantity(
        product=product_title,
        specs=specs,
        area_m2=area_m2,
        lineal_m=lineal_m,
        width_m=width_m,
        height_m=height_m,
        runs=runs,
    )

    if quantity.missing_measure is not None:
        logger.info("Quote for %r needs %s", product_title, quantity.missing_measure)
        return json.dumps(
            {
                "quote_available": False,
                "product": product_title,
                "needs": quantity.missing_measure,
                "reason": quantity.coverage_note,
            }
        )

    if not quantity.verified:
        logger.info(
            "Quote refused for %r: quote_rule=%s length_mm=%s width_mm=%s "
            "coverage_m2_per_board=%s boards_per_pallet=%s price_unit=%s",
            product_title,
            specs.quote_rule,
            specs.length_mm,
            specs.width_mm,
            specs.coverage_m2_per_board,
            specs.boards_per_pallet,
            specs.price_unit,
        )
        return json.dumps(
            {
                "quote_available": False,
                "product": product_title,
                "reason": quantity.coverage_note,
            }
        )

    # The 4.8m board's price is for a whole pallet, never per board.
    sold_by_pallet = (specs.price_unit or "board").lower() == "pallet"
    units = quantity.pallets if sold_by_pallet else quantity.boards
    unit_name = "pallet" if sold_by_pallet else quantity.unit

    price = chosen.price_gbp if chosen is not None else result.price_gbp
    unit_price_gbp = None
    total_price_gbp = None
    if price is not None and units is not None:
        unit_price_gbp = float(price)
        total_price_gbp = round(unit_price_gbp * units, 2)

    logger.info(
        "Quote for %r: %s %s(s) at %s = %s (%s)",
        product_title,
        units,
        unit_name,
        unit_price_gbp,
        total_price_gbp,
        quantity.coverage_note,
    )

    next_step = None
    if quantity.measure == "area" and specs.edge_trims:
        next_step = (
            "End this reply by asking whether any edges of the deck are exposed and need "
            "finishing, instead of asking about the basket. Offer each of "
            "edge_trim_options as an <option>, plus <option>No trims needed</option>. One "
            "finish per edge - never both on the same edge. If they pick one, call "
            "get_product_price with its name to show its colours (suggest the one matching "
            "this board if it is listed), then ask how many metres of exposed edge, then "
            "call get_decking_quote with lineal_m; it joins the same estimate."
        )
    elif specs.end_post:
        next_step = (
            "End this reply by saying an End Post Kit, sold separately, finishes each "
            "straight run, and ask whether to add it, offering <option>Add the end "
            "post</option> and <option>No end post needed</option>. If they want it, call "
            "get_product_price with end_post_option and quote the one in the same colour "
            "as this kit, with runs = 1 for one straight run (ask only if they mentioned "
            "corners or several runs)."
        )

    return json.dumps(
        {
            "quote_available": True,
            "product": product_title,
            "next_step": next_step,
            "edge_trim_options": list(specs.edge_trims) or None,
            "end_post_option": specs.end_post,
            "variant": chosen.title if chosen is not None else None,
            "variant_id": chosen.variant_id if chosen is not None else result.variant_id,
            "sku": chosen.sku if chosen is not None else None,
            "order_code": chosen.order_code if chosen is not None else None,
            # TradePrice prices a trade customer's card by the numeric id and SKU.
            "product_id": (result.product_id or "").rsplit("/", 1)[-1] or None,
            "product_handle": result.product_handle,
            "installation_guide_url": specs.installation_guide_url,
            "area_m2": quantity.area_m2,
            "lineal_m": quantity.lineal_m,
            "width_m": quantity.width_m,
            "height_m": quantity.height_m,
            "runs": quantity.runs,
            "quantity": units,
            "unit": unit_name,
            "boards": quantity.boards if quantity.measure == "area" else None,
            "pallets": quantity.pallets,
            "coverage_note": quantity.coverage_note,
            "price_available": total_price_gbp is not None,
            "price_unit": unit_name,
            "units_priced": units,
            "unit_price_gbp": unit_price_gbp,
            "total_price_gbp": total_price_gbp,
        }
    )


def _pick_variant(
    variants: list[ProductVariant], wanted: str | None
) -> tuple[ProductVariant | None, str | None]:
    """(variant, error) - an unmatched colour is re-offered, never guessed."""
    if len(variants) <= 1:
        return (variants[0] if variants else None), None
    if not wanted or not wanted.strip():
        return None, "variant_required"
    target = _normalize(wanted)
    for variant in variants:
        if _normalize(variant.title) == target:
            return variant, None
    return None, "variant_not_matched"


def _normalize(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())
