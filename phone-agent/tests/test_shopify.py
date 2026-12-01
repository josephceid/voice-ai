import io
import json
from unittest.mock import MagicMock, patch

from voice_ai.pipeline.shopify import (
    _MAX_SEARCH_ATTEMPTS,
    ShopifyClient,
    ShopifyGraphQLError,
    ShopifyOrderLookup,
    ShopifyProductPriceLookup,
    _search_phrases,
)
from voice_ai.pipeline.tools import ProductOption


def _token_response(access_token: str = "shpat_fake", expires_in: int = 86399) -> io.BytesIO:
    return io.BytesIO(
        json.dumps(
            {"access_token": access_token, "scope": "read_orders", "expires_in": expires_in}
        ).encode()
    )


def _graphql_response(data: dict) -> io.BytesIO:
    return io.BytesIO(json.dumps({"data": data}).encode())


def _graphql_error_response(errors: list[dict]) -> io.BytesIO:
    return io.BytesIO(json.dumps({"errors": errors}).encode())


def _fulfilled_order_orders_payload(
    company: str | None, created_at: str, tracking_number: str | None = None
) -> dict:
    fulfillment: dict = {
        "createdAt": created_at,
        "trackingInfo": [{"company": company, "number": tracking_number}],
    }
    return {
        "orders": {
            "edges": [
                {
                    "node": {
                        "name": "#12345",
                        "displayFulfillmentStatus": "FULFILLED",
                        "fulfillments": [fulfillment],
                    }
                }
            ]
        }
    }


def test_client_fetches_and_reuses_the_access_token() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"ok": True}),
            _graphql_response({"ok": True}),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        client.graphql("query { x }", {})
        client.graphql("query { x }", {})

    # 3 calls total: 1 token fetch + 2 graphql calls - the token was reused,
    # not re-fetched on the second graphql() call.
    assert fake_urlopen.call_count == 3
    token_request = fake_urlopen.call_args_list[0].args[0]
    assert token_request.full_url == "https://test.myshopify.com/admin/oauth/access_token"
    assert token_request.get_method() == "POST"
    assert b"grant_type=client_credentials" in token_request.data
    assert b"client_id=id" in token_request.data
    assert b"client_secret=secret" in token_request.data

    graphql_request = fake_urlopen.call_args_list[1].args[0]
    assert graphql_request.get_header("X-shopify-access-token") == "shpat_fake"
    assert "/admin/api/" in graphql_request.full_url
    assert graphql_request.full_url.endswith("/graphql.json")


def test_client_refreshes_the_token_once_expired() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(access_token="first-token", expires_in=0),
            _graphql_response({"ok": True}),
            _token_response(access_token="second-token", expires_in=86399),
            _graphql_response({"ok": True}),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        client.graphql("query { x }", {})
        client.graphql("query { x }", {})

    assert fake_urlopen.call_count == 4
    second_graphql_request = fake_urlopen.call_args_list[3].args[0]
    assert second_graphql_request.get_header("X-shopify-access-token") == "second-token"


def test_graphql_raises_on_a_top_level_errors_response() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_error_response([{"message": "Field 'bogus' doesn't exist"}]),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        try:
            client.graphql("query { bogus }", {})
            raise AssertionError("expected ShopifyGraphQLError")
        except ShopifyGraphQLError as exc:
            assert "bogus" in str(exc)


def test_order_lookup_returns_not_found_for_no_matching_order() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"orders": {"edges": []}}),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyOrderLookup(client).get_order_status("00000")

    assert result.status == "not_found"


def test_order_lookup_returns_processing_for_an_unfulfilled_order() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response(
                {
                    "orders": {
                        "edges": [
                            {
                                "node": {
                                    "name": "#67890",
                                    "displayFulfillmentStatus": "UNFULFILLED",
                                    "fulfillments": [],
                                }
                            }
                        ]
                    }
                }
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyOrderLookup(client).get_order_status("67890")

    assert result.status == "processing"


def test_order_lookup_returns_shipped_with_carrier_and_date_for_a_fulfilled_order() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response(
                _fulfilled_order_orders_payload("Royal Mail", "2026-08-28T10:00:00Z")
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyOrderLookup(client).get_order_status("12345")

    assert result.status == "shipped"
    assert result.carrier == "Royal Mail"
    assert result.shipped_date == "2026-08-28"


def test_order_lookup_returns_tracking_number_for_a_fulfilled_order() -> None:
    # get_tracking_details (pipeline/tools.py / pipeline/ship24.py) needs
    # this as input - real incident confirmed via a live test order (Royal
    # Mail number "VU000000000GB") that motivated the Ship24 integration.
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response(
                _fulfilled_order_orders_payload(
                    "Royal Mail", "2026-08-28T10:00:00Z", tracking_number="VU000000000GB"
                )
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyOrderLookup(client).get_order_status("12345")

    assert result.tracking_number == "VU000000000GB"


def test_order_lookup_leaves_tracking_number_none_when_shopify_omits_it() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response(
                _fulfilled_order_orders_payload("Royal Mail", "2026-08-28T10:00:00Z")
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyOrderLookup(client).get_order_status("12345")

    assert result.tracking_number is None


def test_order_lookup_queries_name_for_a_purely_numeric_order_number() -> None:
    # Spacing variance (STT/model formatting - "1 2 3 4 5") is normalized
    # away. No "#" prefix - confirmed empirically against the real store
    # (see get_order_status's comment) that Shopify's name search matches
    # the bare digits regardless of a store's own name-prefix format.
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"orders": {"edges": []}}),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        ShopifyOrderLookup(client).get_order_status("1 2 3 4 5")

    graphql_request = fake_urlopen.call_args_list[1].args[0]
    sent_body = json.loads(graphql_request.data)
    assert sent_body["variables"] == {"searchQuery": "name:12345"}


def test_order_lookup_queries_name_for_an_alphanumeric_order_number() -> None:
    # Follow-up to the "M94TWEQ" incident (see get_order_status's comment):
    # this used to query confirmation_number once letters were present,
    # on the unconfirmed assumption that customers are given the
    # confirmation number rather than the order name - confirmed since,
    # against the real store, to be the wrong field. Always name now,
    # regardless of whether the input is purely numeric or alphanumeric.
    # Dashes/spaces (plausible spoken-readback formatting) are normalized
    # away; letters are kept (not stripped) and uppercased.
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"orders": {"edges": []}}),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        ShopifyOrderLookup(client).get_order_status("test-1020")

    graphql_request = fake_urlopen.call_args_list[1].args[0]
    sent_body = json.loads(graphql_request.data)
    assert sent_body["variables"] == {"searchQuery": "name:TEST1020"}


def test_product_price_lookup_returns_not_found_for_no_matching_product() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"products": {"edges": []}}),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("nonexistent product")

    assert result.found is False


def test_product_price_lookup_returns_price_and_stock_for_a_matching_product() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response(
                {
                    "products": {
                        "edges": [
                            {
                                "node": {
                                    "title": "Standard Decking Board",
                                    "variants": {
                                        "edges": [
                                            {"node": {"price": "34.99", "inventoryQuantity": 12}}
                                        ]
                                    },
                                }
                            }
                        ]
                    }
                }
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("decking board")

    assert result.found is True
    assert result.product_title == "Standard Decking Board"
    assert result.price_gbp == "34.99"
    assert result.in_stock is True

    graphql_request = fake_urlopen.call_args_list[1].args[0]
    sent_body = json.loads(graphql_request.data)
    assert sent_body["variables"] == {"searchQuery": "status:active AND title:*decking board*"}


def test_product_price_lookup_marks_out_of_stock_when_quantity_is_zero() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response(
                {
                    "products": {
                        "edges": [
                            {
                                "node": {
                                    "title": "Standard Decking Board",
                                    "variants": {
                                        "edges": [
                                            {"node": {"price": "34.99", "inventoryQuantity": 0}}
                                        ]
                                    },
                                }
                            }
                        ]
                    }
                }
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("decking board")

    assert result.in_stock is False


def test_product_price_lookup_returns_options_for_a_broad_match() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response(
                {
                    "products": {
                        "edges": [
                            {
                                "node": {
                                    "id": "gid://shopify/Product/1",
                                    "title": (
                                        "LeafDeck Composite Decking T-Fixing Clips With Screws - "
                                        "Pack of 100 - [Black]"
                                    ),
                                    "variants": {
                                        "edges": [
                                            {"node": {"price": "9.98", "inventoryQuantity": 50}}
                                        ]
                                    },
                                }
                            },
                            {
                                "node": {
                                    "id": "gid://shopify/Product/2",
                                    "title": "3.6m Woodgrain Composite Decking Board",
                                    "variants": {
                                        "edges": [
                                            {"node": {"price": "29.98", "inventoryQuantity": 12}}
                                        ]
                                    },
                                }
                            },
                            {
                                "node": {
                                    "id": "gid://shopify/Product/3",
                                    "title": "4.8m Composite Decking Board",
                                    "variants": {
                                        "edges": [
                                            {"node": {"price": "49.98", "inventoryQuantity": 8}}
                                        ]
                                    },
                                }
                            },
                        ]
                    }
                }
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("composite decking")

    assert result.found is True
    # Two different ranges, so the customer picks a range first. Ordered
    # by how closely each range NAME matches what they said (not by
    # Shopify's own ordering, which measured against the live store is not
    # relevance): the 4.8m name adds fewer words they never said. Each
    # carries its price for the button's second line.
    assert result.product_options == [
        ProductOption(
            "gid://shopify/Product/3",
            "4.8m Composite Decking Board",
            choice="4.8m Composite Decking Board · £49.98",
            kind="range",
        ),
        ProductOption(
            "gid://shopify/Product/2",
            "3.6m Woodgrain Composite Decking Board",
            choice="3.6m Woodgrain Composite Decking Board · £29.98",
            kind="range",
        ),
    ]


def test_board_search_excludes_step_boards() -> None:
    # The customer asking for decking boards should not be offered a step
    # board, even though its title contains the word "Board".
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response(
                {
                    "products": {
                        "edges": [
                            {
                                "node": {
                                    "title": (
                                        "LeafDeck Composite Decking Step Board - 3.6m - [Black]"
                                    ),
                                    "variants": {
                                        "edges": [
                                            {"node": {"price": "39.98", "inventoryQuantity": 10}}
                                        ]
                                    },
                                }
                            },
                            {
                                "node": {
                                    "title": "3.6m Woodgrain Composite Decking Board - Black",
                                    "variants": {
                                        "edges": [
                                            {"node": {"price": "29.98", "inventoryQuantity": 10}}
                                        ]
                                    },
                                }
                            },
                        ]
                    }
                }
            ),
        ]
    )
    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient("test.myshopify.com", "id", "secret")
        result = ShopifyProductPriceLookup(client).get_product_price("composite decking boards")

    assert (
        result.product_options
        == [
            ProductOption(
                "gid://shopify/Product/2", "3.6m Woodgrain Composite Decking Board - Black"
            )
        ]
        or result.product_title == "3.6m Woodgrain Composite Decking Board - Black"
    )


def test_search_phrases_narrow_from_the_front() -> None:
    # Real incident: a caller asked for "three point six meter wood grain
    # composite decking board" - which IS the product, spoken aloud. The
    # store lists it as "3.6m Woodgrain Composite Decking Board", the whole
    # phrase went to Shopify as one literal substring, matched nothing
    # twice, and the caller was told it couldn't be found.
    #
    # Words are dropped from the FRONT because the spoken-form mismatches
    # cluster at the start ("three point six meter" vs "3.6m", "wood grain"
    # vs "Woodgrain") while the distinguishing noun sits at the end.
    phrases = _search_phrases("three point six meter wood grain composite decking board")

    assert phrases[0] == "three point six meter wood grain composite decking board"
    assert "composite decking board" in phrases, "must narrow to the part that matches"
    # Each attempt is strictly shorter than the last.
    assert all(len(b.split()) < len(a.split()) for a, b in zip(phrases, phrases[1:], strict=False))


def test_search_phrases_never_narrow_to_a_single_generic_word() -> None:
    # A one-word search would match almost anything in a real catalogue,
    # and quoting a caller the wrong product's price is far worse than
    # failing to find theirs.
    assert all(len(p.split()) >= 2 for p in _search_phrases("wood grain composite decking board"))


def test_search_phrases_still_searches_a_one_word_name() -> None:
    # The two-word floor is about not *narrowing* to one word, not about
    # refusing to search a name that is genuinely one word.
    assert _search_phrases("decking") == ["decking"]
    assert _search_phrases("   ") == []


def test_search_phrases_are_bounded() -> None:
    # Each attempt is a network round trip, so a rambling product name
    # cannot turn one lookup into dozens of Shopify queries.
    assert len(_search_phrases(" ".join(f"word{i}" for i in range(40)))) <= _MAX_SEARCH_ATTEMPTS


def _product_node(product_id: str, title: str, price: str = "29.98") -> dict:
    return {
        "node": {
            "id": product_id,
            "title": title,
            "metafields": {
                "edges": [
                    {"node": {"key": "quote_rule", "value": "standard_2_per_m2"}},
                    {"node": {"key": "length_mm", "value": "3600"}},
                    {"node": {"key": "width_mm", "value": "145"}},
                ]
            },
            "status": "ACTIVE",
            "variants": {
                "edges": [
                    {
                        "node": {
                            "legacyResourceId": "44716823642",
                            "price": price,
                            "inventoryQuantity": 12,
                        }
                    }
                ]
            },
        }
    }


def test_product_lookup_carries_the_variant_id_the_cart_needs() -> None:
    # legacyResourceId, not the product's gid: Shopify's Ajax cart takes
    # the numeric VARIANT id. Without this the storefront's "Add to cart"
    # step has nothing exact to add.
    title = "3.6m Woodgrain Composite Decking Board - Black"
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"products": {"edges": [_product_node("gid://x/1", title)]}}),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_by_reference(title)

    assert result.found is True
    assert result.variant_id == "44716823642"


def test_get_product_by_reference_refuses_a_draft_product_looked_up_by_id() -> None:
    # A direct id lookup bypasses the search filter entirely, so it has
    # to check status itself. Real data, not a hypothetical: the copied
    # production catalogue left 106 DRAFT products in this store, 35 of
    # them sharing a title exactly with an ACTIVE one.
    node = _product_node("gid://shopify/Product/9", "3.6m Woodgrain Composite Decking Board")[
        "node"
    ]
    node["status"] = "DRAFT"
    fake_urlopen = MagicMock(side_effect=[_token_response(), _graphql_response({"product": node})])

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_by_reference(
            "gid://shopify/Product/9"
        )

    assert result.found is False


def test_get_product_by_reference_resolves_an_exact_title_and_reads_its_specs() -> None:
    # The model passes the TITLE, not the id - measured against
    # amazon.nova-lite-v1:0, which returned the title as the argument on
    # every run and once a gid with its prefix stripped off. See
    # ShopifyProductPriceLookup.get_product_by_reference's docstring.
    title = "3.6m Woodgrain Composite Decking Board - Anthracite"
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"products": {"edges": [_product_node("gid://x/1", title)]}}),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_by_reference(title)

    assert result.found is True
    assert result.product_title == title
    assert result.specs is not None
    assert result.specs.quote_rule == "standard_2_per_m2"
    assert result.specs.width_mm == 145
    # A quoted phrase, so the whole title is one search term.
    sent = json.loads(fake_urlopen.call_args_list[1].args[0].data)
    assert sent["variables"]["searchQuery"] == f'status:active AND title:"{title}"'


def test_get_product_by_reference_refuses_a_near_miss_instead_of_matching_it() -> None:
    # The entire point of pinning the choice: a title that isn't exactly a
    # catalogue title must re-offer the options, never quote the closest
    # product. "Woodgrain Composite Decking Board" (no colour, no size) is
    # exactly what _search_phrases would have happily matched.
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response(
                {
                    "products": {
                        "edges": [
                            _product_node(
                                "gid://x/1", "3.6m Woodgrain Composite Decking Board - Black"
                            )
                        ]
                    }
                }
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_by_reference(
            "Woodgrain Composite Decking Board"
        )

    assert result.found is False


def test_get_product_by_reference_matches_a_title_ignoring_case_and_spacing_only() -> None:
    title = "3.6m Woodgrain Composite Decking Board - Teak"
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"products": {"edges": [_product_node("gid://x/1", title)]}}),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_by_reference(
            "  3.6m woodgrain  composite decking board - TEAK "
        )

    assert result.found is True


def test_get_product_by_reference_resolves_a_title_the_model_stripped_brackets_from() -> None:
    # Real observed model output, not hypothetical: asked to copy the title
    # character for character, amazon.nova-lite-v1:0 returned
    # "... - 3.6m - Anthracite" for a catalogue title of "... - [Anthracite]".
    # The quoted-phrase search finds nothing for that (confirmed against the
    # live store), so the leading-words search is what resolves it.
    catalogue_title = "LeafDeck Composite Wide Decking Board - 3.6m - [Anthracite]"
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"products": {"edges": []}}),
            _graphql_response(
                {
                    "products": {
                        "edges": [
                            _product_node("gid://x/1", catalogue_title, price="49.98"),
                            _product_node(
                                "gid://x/2",
                                "LeafDeck Composite Wide Decking Board - 3.6m - [Brown]",
                                price="49.98",
                            ),
                        ]
                    }
                }
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_by_reference(
            "LeafDeck Composite Wide Decking Board - 3.6m - Anthracite"
        )

    assert result.found is True
    assert result.product_title == catalogue_title
    # The Brown product was in the same result set and was not picked.
    second_search = json.loads(fake_urlopen.call_args_list[2].args[0].data)
    assert (
        second_search["variables"]["searchQuery"]
        == "status:active AND title:*LeafDeck Composite Wide Decking*"
    )


def test_decoration_tolerance_does_not_let_a_different_colour_match() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"products": {"edges": []}}),
            _graphql_response(
                {
                    "products": {
                        "edges": [
                            _product_node(
                                "gid://x/2",
                                "LeafDeck Composite Wide Decking Board - 3.6m - [Brown]",
                            )
                        ]
                    }
                }
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_by_reference(
            "LeafDeck Composite Wide Decking Board - 3.6m - Anthracite"
        )

    assert result.found is False


def _titled(product_id: str, title: str) -> dict:
    node = _product_node(product_id, title)
    return node


def _search_response(*titles: str) -> io.BytesIO:
    return _graphql_response(
        {
            "products": {
                "edges": [_titled(f"gid://shopify/Product/{i}", t) for i, t in enumerate(titles)]
            }
        }
    )


def test_a_length_the_customer_gave_is_never_answered_with_another_length() -> None:
    # The reported bug, reproduced against the live store before it was
    # fixed: asking for 3.6m boards returned the 4.8m range. _search_phrases
    # drops leading words until something matches, and the length is the
    # first word, so "3.6m composite decking board" degraded to "composite
    # decking board" - which matches 4.8m perfectly well.
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _search_response(
                "LeafDeck Composite Decking Board - 4.8m - [Black]",
                "LeafDeck Composite Decking Board - 4.8m - [Ash]",
            ),
            # The degraded phrase finds the same 4.8m products again.
            _search_response("LeafDeck Composite Decking Board - 4.8m - [Black]"),
            _search_response("LeafDeck Composite Decking Board - 4.8m - [Black]"),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("3.6m composite decking board")

    assert result.found is False


def test_the_plain_board_wins_over_step_and_wide_boards_of_the_same_length() -> None:
    # All four titles contain every word the customer said, so matches
    # alone cannot choose - the tie-break is how many words each title adds
    # that they never said. Live-store ordering put the step boards first.
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _search_response(
                "LeafDeck Composite Decking Step Board - 3.6m - [Brown]",
                "LeafDeck Composite Wide Decking Step Board - 3.6m - [Anthracite]",
                "LeafDeck Composite Decking Board - 3.6m",
                "LeafDeck Composite Decking L Trim - 3.6m - [Ash]",
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("3.6m composite decking board")

    assert result.found is True
    assert result.product_title == "LeafDeck Composite Decking Board - 3.6m"
    # One product, so nothing to choose between - the colours are variants.
    assert result.product_options is None


def test_no_length_given_offers_each_length_rather_than_picking_one() -> None:
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _search_response(
                "LeafDeck Composite Decking Board - 3.6m",
                "LeafDeck Composite Decking Board - 4.8m - [Black]",
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("composite decking board")

    assert result.found is True
    assert result.product_options is not None
    # Offered as ranges: the 4.8m colour a customer later picks comes
    # from that range's own list, not from this one.
    assert [o.title for o in result.product_options] == [
        "LeafDeck Composite Decking Board - 3.6m",
        "LeafDeck Composite Decking Board - 4.8m",
    ]
    assert all(o.kind == "range" for o in result.product_options)


def test_two_active_products_with_the_same_title_are_offered_once() -> None:
    # This catalogue really does carry duplicates - 35 title pairs came
    # across with the production copy.
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _search_response(
                "LeafDeck Composite Decking Board - 4.8m - [Black]",
                "LeafDeck Composite Decking Board - 4.8m - [Black]",
                "LeafDeck Composite Decking Board - 4.8m - [Ash]",
            ),
        ]
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("4.8m decking board")

    assert result.product_options is not None
    # One range, so its colours - alphabetical, and Black only once.
    assert [o.title for o in result.product_options] == [
        "LeafDeck Composite Decking Board - 4.8m - [Ash]",
        "LeafDeck Composite Decking Board - 4.8m - [Black]",
    ]


def test_a_bare_decimal_is_read_as_a_board_length() -> None:
    from voice_ai.pipeline.shopify import _size_token

    # "premiumboard 3.6" meant nothing before - reported from a real session.
    assert _size_token("premiumboard 3.6") == "3.6m"
    assert _size_token("3.6m composite") == "3.6m"
    assert _size_token("4.8 m boards") == "4.8m"
    # A whole number still needs its "m", or a pack size is a length.
    assert _size_token("clips pack of 100") is None


def test_range_names_lose_only_the_colour() -> None:
    from voice_ai.pipeline.shopify import _range_name

    assert _range_name("PremiumBoard Weathered 3.6m - Driftwood") == "PremiumBoard Weathered 3.6m"
    assert (
        _range_name("LeafDeck Composite Decking Board - 4.8m - [Black]")
        == "LeafDeck Composite Decking Board - 4.8m"
    )
    # A last segment with a digit is the length, not a colour.
    assert (
        _range_name("LeafDeck Composite Decking Board - 3.6m")
        == "LeafDeck Composite Decking Board - 3.6m"
    )
    assert (
        _range_name("ProDeck Transcend Decking Board - Grooved Edge - Lava Rock")
        == "ProDeck Transcend Decking Board - Grooved Edge"
    )


def test_matches_across_ranges_are_offered_as_ranges_not_one_short_name() -> None:
    # The reported bug: "premiumboard 3.6" offered only Weathered, because
    # the tie-break preferred titles adding fewest words - which measured
    # how short the colour names were, not relevance.
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _search_response(
                "PremiumBoard Weathered 3.6m - Driftwood",
                "PremiumBoard Weathered 3.6m - Vintage",
                "PremiumBoard Enhanced Grain Decking 3.6m - Antique Oak",
                "PremiumBoard Enhanced Grain Decking 3.6m - Jarrah",
                "PremiumBoard Enhanced Grain Decking 3.6m - Burnt Cedar",
            ),
        ]
    )
    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("premiumboard 3.6")

    assert result.product_options is not None
    assert {o.title: o.choice for o in result.product_options} == {
        "PremiumBoard Weathered 3.6m": "PremiumBoard Weathered 3.6m · 2 colours · from £29.98",
        "PremiumBoard Enhanced Grain Decking 3.6m": (
            "PremiumBoard Enhanced Grain Decking 3.6m · 3 colours · from £29.98"
        ),
    }
    assert all(o.kind == "range" for o in result.product_options)


def test_decking_words_are_kept_out_of_the_shopify_search() -> None:
    # Shopify's title search needs every word, and no Weathered or
    # Grip-Plus title contains "decking" - so searching for it made them
    # impossible to find, whatever the ranking did afterwards.
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _search_response("PremiumBoard Weathered 3.6m - Driftwood"),
        ]
    )
    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        ShopifyProductPriceLookup(client).get_product_price("premiumboard decking")

    sent = json.loads(fake_urlopen.call_args_list[1].args[0].data)
    assert sent["variables"]["searchQuery"] == "status:active AND title:*premiumboard*"


def test_a_pallet_price_is_labelled_as_one() -> None:
    # Unlabelled, the 4.8m board's "from £2,939.02" sat next to the 3.6m
    # board's "from £29.98" and read as a board a hundred times the price.
    pallet = _product_node(
        "gid://shopify/Product/9", "LeafDeck Composite Decking Board - 4.8m - [Ash]"
    )
    pallet["node"]["metafields"]["edges"] += [
        {"node": {"key": "price_unit", "value": "pallet"}},
        {"node": {"key": "boards_per_pallet", "value": "98"}},
    ]
    other = _product_node(
        "gid://shopify/Product/10", "LeafDeck Composite Decking Board - 4.8m - [Teak]"
    )
    other["node"]["metafields"]["edges"] = pallet["node"]["metafields"]["edges"]
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"products": {"edges": [pallet, other]}}),
        ]
    )
    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("4.8m board")

    assert result.product_options is not None
    assert all("per 98-board pallet" in (o.choice or "") for o in result.product_options)


def _standard_search(product_name: str) -> tuple[MagicMock, object]:
    standard = _product_node("gid://shopify/Product/1", "LeafDeck Composite Decking Board - 3.6m")
    wide = _product_node(
        "gid://shopify/Product/2", "LeafDeck Composite Wide Decking Board - 3.6m - [Brown]"
    )
    wide["node"]["metafields"]["edges"][0] = {
        "node": {"key": "quote_rule", "value": "no_verified_rate"}
    }
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _graphql_response({"products": {"edges": [wide, standard]}}),
        ]
    )
    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price(product_name)
    return fake_urlopen, result


def test_the_tools_own_example_phrase_finds_the_standard_board() -> None:
    # "standard 3.6m board" is the example in get_product_price's own
    # description, and it found nothing after "board" stopped being sent
    # to Shopify: no title contains "standard", so the search asked for a
    # word nothing has. Reported from a real session as "3.6 standard".
    fake_urlopen, result = _standard_search("standard 3.6m board")

    sent = json.loads(fake_urlopen.call_args_list[1].args[0].data)
    assert sent["variables"]["searchQuery"] == "status:active AND title:*3.6m*"
    assert result.product_title == "LeafDeck Composite Decking Board - 3.6m"
    assert result.product_options is None


def test_standard_means_the_product_quoted_by_the_standard_rule() -> None:
    # The knowledge base defines the standard board as the one the
    # standard_2_per_m2 rule applies to, so that is what "standard" matches:
    # the product's own metafield, not anything in its title. Both of these
    # are 3.6m composite decking boards; only one is the standard board.
    _, result = _standard_search("3.6 standard")

    assert result.product_title == "LeafDeck Composite Decking Board - 3.6m"


def test_edge_trims_are_read_from_the_boards_own_metafield() -> None:
    from voice_ai.pipeline.shopify import _specs_from_metafields

    node = {
        "metafields": {
            "edges": [
                {
                    "node": {
                        "key": "edge_trims",
                        "value": "LeafDeck Composite Decking L Trim - 3.6m; "
                        "LeafDeck Composite Decking Bullnose Edge Trim - 2.2m;",
                    }
                }
            ]
        }
    }

    assert _specs_from_metafields(node).edge_trims == (
        "LeafDeck Composite Decking L Trim - 3.6m",
        "LeafDeck Composite Decking Bullnose Edge Trim - 2.2m",
    )


def test_asking_for_step_boards_finds_step_boards() -> None:
    # Found by live testing: "step" is an accessory word to the board
    # filter, so a request FOR step boards excluded them and the customer
    # was told nothing matched.
    fake_urlopen = MagicMock(
        side_effect=[
            _token_response(),
            _search_response("LeafDeck Composite Decking Step Board - 3.6m - [Black]"),
        ]
    )
    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("step boards")

    assert result.found is True
    assert result.product_title == "LeafDeck Composite Decking Step Board - 3.6m - [Black]"


def _metafield_node(**values: str) -> dict:
    return {"metafields": {"edges": [{"node": {"key": k, "value": v}} for k, v in values.items()]}}


def test_the_end_post_and_installation_guide_are_read_from_metafields() -> None:
    from voice_ai.pipeline.shopify import _specs_from_metafields

    specs = _specs_from_metafields(
        _metafield_node(
            end_post=" LeafRail Composite Balustrade End Post Kit ",
            installation_guide_url="https://greenleaf.example/pages/balustrade-guide",
        )
    )

    assert specs.end_post == "LeafRail Composite Balustrade End Post Kit"
    assert specs.installation_guide_url == "https://greenleaf.example/pages/balustrade-guide"


def test_an_installation_guide_that_is_not_plain_https_is_dropped() -> None:
    # It becomes a link a customer clicks.
    from voice_ai.pipeline.shopify import _specs_from_metafields

    for value in ("javascript:alert(1)", "http://example.com/guide", "https://a b", ""):
        specs = _specs_from_metafields(_metafield_node(installation_guide_url=value))
        assert specs.installation_guide_url is None, value


def test_only_a_published_product_gets_a_page_handle() -> None:
    from voice_ai.pipeline.shopify import _product_result

    variants = {"edges": [{"node": {"legacyResourceId": 1, "title": "Default Title"}}]}
    published = {
        "id": "gid://shopify/Product/1",
        "title": "Kit",
        "handle": "kit",
        "onlineStoreUrl": "https://shop.example/products/kit",
        "variants": variants,
    }
    unpublished = {**published, "onlineStoreUrl": None}

    assert _product_result(published).product_handle == "kit"
    assert _product_result(unpublished).product_handle is None


def _searches_sent(fake_urlopen: MagicMock) -> list[str]:
    return [
        json.loads(call.args[0].data)["variables"]["searchQuery"]
        for call in fake_urlopen.call_args_list[1:]
    ]


def test_a_plural_is_searched_as_the_singular_the_title_uses() -> None:
    # Measured against the live store: "living wall panels" found no living
    # wall panel, because Shopify matches whole title words and every title
    # says "Panel".
    title = "LeafWall Artificial Living Wall Panel – 1m × 1m – Tropical Fern Fusion"
    fake_urlopen = MagicMock(side_effect=[_token_response(), _search_response(title)])
    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("living wall panels")

    assert result.product_title == title
    assert _searches_sent(fake_urlopen) == ["status:active AND title:*living wall panel*"]


def test_singular_leaves_words_that_only_look_plural() -> None:
    from voice_ai.pipeline.shopify import _singular

    assert [_singular(w) for w in ("panels", "posts", "trims", "kits")] == [
        "panel",
        "post",
        "trim",
        "kit",
    ]
    assert [_singular(w) for w in ("grass", "glass", "cactus", "bus", "yes")] == [
        "grass",
        "glass",
        "cactus",
        "bus",
        "yes",
    ]


def test_flower_is_tried_as_floral_before_a_word_is_dropped() -> None:
    # Every title says "Floral"; customers - and the knowledge base - say
    # "flower". Dropping "flower" first would have matched every wall panel.
    empty = _graphql_response({"products": {"edges": []}})
    title = "LeafWall Artificial Floral Wall Panel – 500mm × 500mm – Peach Blossom"
    fake_urlopen = MagicMock(side_effect=[_token_response(), empty, _search_response(title)])
    with patch("urllib.request.urlopen", fake_urlopen):
        client = ShopifyClient(
            shop_domain="test.myshopify.com", client_id="id", client_secret="secret"
        )
        result = ShopifyProductPriceLookup(client).get_product_price("flower wall panels")

    assert result.product_title == title
    assert _searches_sent(fake_urlopen) == [
        "status:active AND title:*flower wall panel*",
        "status:active AND title:*floral wall panel*",
    ]


def test_title_colour_is_what_the_range_name_strips() -> None:
    from voice_ai.pipeline.shopify import title_colour

    assert title_colour("LeafRail Composite Balustrade Kit - [Anthracite]") == "Anthracite"
    assert title_colour("PremiumBoard Weathered 3.6m - Driftwood") == "Driftwood"
    assert title_colour("LeafDeck Composite Decking Board - 4.8m - [Ash]") == "Ash"
    # A length is never a colour.
    assert title_colour("LeafDeck Composite Decking Board - 3.6m") is None
    assert title_colour("LeafFence End Post Kit - 2.4m") is None
