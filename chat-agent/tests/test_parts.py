from parts import from_model_text, order_status_part, quote_part


def test_plain_text_is_one_text_part() -> None:
    assert from_model_text("  Hello there.  ") == [{"type": "text", "text": "Hello there."}]


def test_an_inline_option_list_becomes_an_options_part_and_leaves_the_sentence() -> None:
    parts = from_model_text(
        "Which colour would you like: <option>Black</option>, <option>Anthracite</option> "
        "or <option>Teak</option>?"
    )

    assert parts == [
        {"type": "text", "text": "Which colour would you like?"},
        {
            "type": "options",
            "options": [
                {"label": "Black", "detail": None},
                {"label": "Anthracite", "detail": None},
                {"label": "Teak", "detail": None},
            ],
        },
    ]


def test_an_option_detail_is_split_from_its_label() -> None:
    parts = from_model_text(
        "Here are the ranges.\n<option>LeafDeck Board · 6 colours · from £29.98</option>"
    )

    assert parts[0] == {"type": "text", "text": "Here are the ranges."}
    assert parts[1]["options"] == [{"label": "LeafDeck Board", "detail": "6 colours · from £29.98"}]


def test_an_option_mid_sentence_keeps_its_label_in_the_text() -> None:
    parts = from_model_text("You could go for <option>Black</option> if you like dark tones.")

    assert parts[0]["text"] == "You could go for Black if you like dark tones."


def test_blocks_the_model_writes_out_of_habit_are_dropped() -> None:
    parts = from_model_text(
        "It shipped.\n\nORDER_STATUS\nOrder no: 1002\nEND_ORDER_STATUS\n\n"
        "CART_OFFER\nVariant: 123\nEND_CART_OFFER"
    )

    assert parts == [{"type": "text", "text": "It shipped."}]


def test_a_quote_part_carries_every_basket_card_field() -> None:
    part = quote_part(
        {
            "product": "LeafDeck Composite Decking Board - 3.6m",
            "variant": "Anthracite",
            "variant_id": "57255200227668",
            "product_id": "15788948160852",
            "sku": "DB-36-ANT",
            "order_code": "T020964",
            "units_priced": 50,
            "price_unit": "board",
            "total_price_gbp": 1499.0,
            "coverage_note": "25m² x 2   boards/m²\n= 50 boards",
            "product_handle": "enhanced-woodgrain-board",
            "installation_guide_url": None,
        }
    )

    assert part == {
        "type": "quote",
        "product": "LeafDeck Composite Decking Board - 3.6m",
        "variant": "Anthracite",
        "variant_id": "57255200227668",
        "product_id": "15788948160852",
        "sku": "DB-36-ANT",
        "order_code": "T020964",
        "quantity": 50,
        "unit": "board",
        "total_gbp": 1499.0,
        # One line, whatever whitespace the rule's note had.
        "basis": "25m² x 2 boards/m² = 50 boards",
        "handle": "enhanced-woodgrain-board",
        "guide_url": None,
    }


def test_a_single_variant_products_default_title_is_not_a_colour() -> None:
    part = quote_part(
        {
            "product": "Trim",
            "variant": "Default Title",
            "variant_id": "1",
            "units_priced": 2,
            "price_unit": "trim",
            "total_price_gbp": 10.0,
        }
    )

    assert part["variant"] is None


def test_a_delivered_order_drops_its_estimate() -> None:
    part = order_status_part(
        {
            "order_number": "1002",
            "status": "shipped",
            "carrier": "Evri",
            "delivered_date": "2026-09-11",
            "estimated_delivery_date": "2026-09-10",
        }
    )

    assert part["delivered_date"] == "2026-09-11"
    assert part["estimated_delivery_date"] is None
