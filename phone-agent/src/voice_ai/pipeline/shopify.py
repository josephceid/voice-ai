"""Shopify Admin API client, and the real OrderLookup implementation
(pipeline/tools.py's OrderLookup ABC) backing it - replaces
MockOrderLookup ("no real backend exists yet") in main.py's
build_call_handler().

Authenticates via the client_credentials grant (client_id + client_secret,
see voice_infra_stack.py's ShopifyCredentials), NOT a pre-issued static
Admin API access token - Shopify stopped issuing those for new custom apps
as of 2026-01-01; apps created via the Dev Dashboard since then get a
client_id/client_secret and exchange them for a real access token
themselves. Confirmed directly against Shopify's own docs, not assumed:
POST https://{shop}.myshopify.com/admin/oauth/access_token,
grant_type=client_credentials, form-encoded - response's access_token is
valid for exactly 86399 seconds (24h), so this has to actually cache and
refresh it, not just fetch once at construction time.

Uses the GraphQL Admin API, not REST - confirmed directly against
Shopify's own docs that REST is legacy (critical endpoints, including
products, already stopped working Feb 2025) and being sunset in annual
waves. Don't add a REST-based path here even for something that looks
simpler that way.
"""

import json
import logging
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from typing import Any

from voice_ai.logging_utils import log_with_fields
from voice_ai.pipeline.material_calculator import ProductSpecs
from voice_ai.pipeline.tools import (
    OrderLookup,
    OrderStatusResult,
    ProductOption,
    ProductPriceLookup,
    ProductPriceResult,
    ProductVariant,
)

logger = logging.getLogger(__name__)

# Shopify versions its API quarterly (e.g. "2026-07") - each version stays
# supported for at least a year, so this doesn't need bumping often, but
# does need bumping eventually. Check https://shopify.dev/docs/api/admin
# for the current stable version before assuming this is still right.
_API_VERSION = "2026-07"

# Refresh this many seconds before the token's real expiry (always 86399s /
# 24h per Shopify's docs), so a request in flight never straddles the
# actual expiry moment.
_TOKEN_REFRESH_MARGIN_SECONDS = 60

_ORDER_STATUS_QUERY = """
query($searchQuery: String!) {
  orders(first: 1, query: $searchQuery) {
    edges {
      node {
        name
        displayFulfillmentStatus
        fulfillments(first: 1) {
          createdAt
          trackingInfo {
            company
            number
          }
        }
      }
    }
  }
}
"""

# `products(query: "title:...")`, not `productVariants` - a product name a
# caller says ("standard decking board") matches the *product* title, not
# a variant title (which is usually just the variant option, e.g. "Small /
# Red") - confirmed against Shopify's own products query docs.
#
# EVERY variant is fetched, not just the first. On this catalogue a colour
# is a variant, so reading `variants(first: 1)` answered every colour
# question with Black - a customer who asked to change their quote to
# Anthracite was told the board "only has one variant", and, worse, the
# cart offer would have carried Black's variant id.
#
# The width is affordable and that is measured, not assumed: 100 products
# x 50 variants costs 164 requested / 23 actual against Shopify's 1000
# ceiling, barely more than the 110 that first:1 cost.
# `id` and the greenleaf metafields are what make a quote possible at
# all: the id pins the customer's chosen product so get_decking_quote never
# re-searches by free text (which used to quote the Black board when the
# customer had picked Anthracite), and the metafields carry the
# measurements the knowledge base could not be parsed for reliably - see
# pipeline/material_calculator.py's module docstring.
_PRODUCT_FIELDS = """
        id
        title
        status
        handle
        onlineStoreUrl
        metafields(first: 30, namespace: "greenleaf") {
          edges {
            node {
              key
              value
            }
          }
        }
        variants(first: 50) {
          edges {
            node {
              legacyResourceId
              title
              sku
              barcode
              price
              inventoryQuantity
            }
          }
        }
"""

_PRODUCT_PRICE_QUERY = (
    """
query($searchQuery: String!) {
    products(first: 100, query: $searchQuery) {
    edges {
      node {"""
    + _PRODUCT_FIELDS
    + """      }
    }
  }
}
"""
)

_PRODUCT_BY_ID_QUERY = (
    """
query($id: ID!) {
  product(id: $id) {"""
    + _PRODUCT_FIELDS
    + """  }
}
"""
)


@dataclass
class _CachedToken:
    access_token: str
    expires_at: float


class ShopifyGraphQLError(Exception):
    """Raised when Shopify's GraphQL API returns a top-level `errors` array
    - e.g. an invalid query, or a field the granted scopes don't allow.
    Deliberately a distinct exception (not just letting a KeyError/whatever
    happen) so the session's tool-execution try/except (speech_to_speech.py)
    reports a clear "Tool execution failed" message back to the model
    instead of an opaque one."""


class ShopifyClient:
    def __init__(self, shop_domain: str, client_id: str, client_secret: str) -> None:
        self._shop_domain = shop_domain
        self._client_id = client_id
        self._client_secret = client_secret
        self._cached_token: _CachedToken | None = None

    def graphql(self, query: str, variables: dict[str, object]) -> dict[str, object]:
        request = urllib.request.Request(
            f"https://{self._shop_domain}/admin/api/{_API_VERSION}/graphql.json",
            data=json.dumps({"query": query, "variables": variables}).encode(),
            method="POST",
        )
        request.add_header("X-Shopify-Access-Token", self._access_token())
        request.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(request) as response:  # noqa: S310 - fixed Shopify host, not user input
            body = json.loads(response.read())
        if "errors" in body:
            raise ShopifyGraphQLError(str(body["errors"]))
        data = body["data"]
        assert isinstance(data, dict)
        return data

    def _access_token(self) -> str:
        # A single ShopifyClient instance lives for the whole task's
        # lifetime (constructed once in main.py's build_call_handler()),
        # so caching here means most calls never hit the token endpoint at
        # all - only the first one, and then roughly once every 24h.
        if self._cached_token is None or time.time() >= self._cached_token.expires_at:
            self._cached_token = self._fetch_access_token()
        return self._cached_token.access_token

    def _fetch_access_token(self) -> _CachedToken:
        request = urllib.request.Request(
            f"https://{self._shop_domain}/admin/oauth/access_token",
            data=urllib.parse.urlencode(
                {
                    "grant_type": "client_credentials",
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                }
            ).encode(),
            method="POST",
        )
        request.add_header("Content-Type", "application/x-www-form-urlencoded")
        with urllib.request.urlopen(request) as response:  # noqa: S310 - fixed Shopify host, not user input
            body = json.loads(response.read())
        log_with_fields(
            logger,
            logging.INFO,
            "Refreshed Shopify access token",
            expires_in_seconds=body["expires_in"],
        )
        return _CachedToken(
            access_token=body["access_token"],
            expires_at=time.time() + body["expires_in"] - _TOKEN_REFRESH_MARGIN_SECONDS,
        )


class ShopifyOrderLookup(OrderLookup):
    def __init__(self, client: ShopifyClient) -> None:
        self._client = client

    def get_order_status(self, order_number: str) -> OrderStatusResult:
        # Real incident, not a hypothetical: a live call gave the
        # alphanumeric order number "M94TWEQ" (confirmed, corrected, and
        # re-confirmed correctly across the transcript - the STT/LLM
        # confirmation flow worked fine). This method used to strip it down
        # to digits-only before querying, guaranteeing not_found regardless
        # of whether a matching order existed - fixed at the time by only
        # stripping whitespace/dashes (not letters), and by querying
        # `confirmation_number` instead of `name` whenever the input
        # contained a letter, on the reasoning that "M94TWEQ" matched
        # Shopify's documented confirmationNumber example format
        # ("XPAV284CT") far better than name's assumed always-digits
        # "#1001" shape.
        #
        # Follow-up, resolving the open question that fix left unconfirmed
        # ("whether Greenleaf Gardens' real customers are actually given the
        # confirmation number vs. the sequential order name"): they're
        # given the order name - always query `name`, never
        # `confirmation_number`. Confirmed empirically against the real
        # store, not guessed: a live order's `name` here is
        # "TEST1020" (this store customizes the name prefix, so the
        # "always digits, #1001-style" assumption behind the old branch was
        # itself wrong) - `name:1020` (just the digits, no "#", no prefix)
        # matched it correctly, `name:TEST1020` (the full name) also
        # matched, and negative controls confirmed the query genuinely
        # discriminates rather than matching everything: `name:9999` and a
        # truncated `name:102` both correctly returned no results, and a
        # second real order ("TEST1021") only matched its own exact
        # number, not the first order's. Shopify's `name` search evidently
        # tokenizes on the letter/digit boundary and ignores "#", so
        # sending just the normalized alphanumeric input - no "#" prefix,
        # no digits-only branch - matches regardless of a store's own name
        # format.
        normalized = "".join(ch for ch in order_number if ch.isalnum()).upper()
        search_query = f"name:{normalized}"
        data = self._client.graphql(_ORDER_STATUS_QUERY, {"searchQuery": search_query})
        orders = data["orders"]
        assert isinstance(orders, dict)
        edges = orders["edges"]
        assert isinstance(edges, list)
        if not edges:
            return OrderStatusResult(status="not_found")

        node = edges[0]["node"]
        fulfillment_status = str(node.get("displayFulfillmentStatus", "")).upper()
        if fulfillment_status != "FULFILLED":
            # Every other Shopify displayFulfillmentStatus value
            # (UNFULFILLED, PARTIALLY_FULFILLED, IN_PROGRESS, SCHEDULED,
            # ON_HOLD, PENDING_FULFILLMENT, OPEN, RESTOCKED,
            # REQUEST_DECLINED) maps to "processing" here - this pipeline's
            # OrderStatusResult only has three states, and "still being
            # prepared, hasn't shipped" is the accurate/safe description
            # for all of them, not just the exact "unfulfilled" case.
            return OrderStatusResult(status="processing")

        fulfillments = node.get("fulfillments") or []
        carrier: str | None = None
        shipped_date: str | None = None
        # Feeds get_tracking_details (pipeline/tools.py / pipeline/ship24.py)
        # - confirmed as a real field on Shopify's own trackingInfo object,
        # not guessed, against a live test order (Royal Mail number
        # "VU000000000GB" on the confirmationNumber-matched incident that
        # motivated the whole Ship24 integration).
        tracking_number: str | None = None
        if fulfillments:
            fulfillment = fulfillments[0]
            tracking_info = fulfillment.get("trackingInfo") or []
            if tracking_info:
                carrier = tracking_info[0].get("company") or None
                tracking_number = tracking_info[0].get("number") or None
            created_at = fulfillment.get("createdAt")
            if created_at:
                shipped_date = str(created_at)[:10]  # ISO8601 -> date only
        return OrderStatusResult(
            status="shipped",
            carrier=carrier,
            shipped_date=shipped_date,
            tracking_number=tracking_number,
        )


# How many progressively-shorter searches to try before giving up, and the
# fewest words a search may be narrowed to.
#
# Real incident: a caller asked for "three point six meter wood grain
# composite decking board" - which IS the product, spoken aloud; the store
# lists it as "3.6m Woodgrain Composite Decking Board". The whole phrase
# went to Shopify as one literal substring and matched nothing, twice, and
# the caller was told the product could not be found and offered a
# callback. Spoken form differs from written form in two ways at once here
# ("three point six meter" vs "3.6m", "wood grain" vs "Woodgrain"), so no
# amount of number normalisation alone would have matched it.
#
# Dropping words from the FRONT is what actually works, confirmed against
# the real store: the distinguishing noun sits at the end of a product
# name while the spoken-form mismatches cluster at the start, so
# "...composite decking board" matched on the seventh attempt. Each
# attempt stays scoped to `title:`, so narrowing can never start matching
# on descriptions or tags and quote the price of an unrelated product -
# telling a caller the wrong price would be far worse than not finding it.
# The floor of two words exists for the same reason: a single generic word
# ("board") would match almost anything in a real catalogue.
_MAX_SEARCH_ATTEMPTS = 8
_MIN_SEARCH_WORDS = 2

# Every product search is scoped to ACTIVE, because the Admin API returns
# drafts and archived products by default and a customer must never be
# quoted one. Not hypothetical: after the production catalogue was copied
# into this store there are 106 DRAFT products, 35 of which share a title
# exactly with an ACTIVE one - including five of the six standard decking
# board colours. Unfiltered, that broke quoting outright rather than just
# risking a draft price: get_product_by_reference finds two title matches
# and (correctly) refuses rather than picking one, so Anthracite, Silver,
# Ash, Brown and Teak could not be quoted at all.
_ACTIVE_ONLY = "status:active"


def _search_phrases(product_name: str) -> list[str]:
    """Progressively less specific searches for a spoken product name."""
    words = product_name.split()
    phrases = []
    for start in range(len(words)):
        remaining = words[start:]
        if len(remaining) < _MIN_SEARCH_WORDS:
            break
        phrases.append(" ".join(remaining))
        if len(phrases) >= _MAX_SEARCH_ATTEMPTS:
            break
    # A one-word name is still worth trying on its own; the floor above is
    # about not *narrowing* to one word, not about refusing to search one.
    return phrases or ([product_name] if product_name.strip() else [])


# Words that never tell two catalogue titles apart, so they should not
# count towards a match either way.
_IGNORED_WORDS = frozenset(
    {"the", "a", "an", "of", "for", "and", "my", "our", "please", "some", "need", "want"}
)

# "3.6m", "4.8 m", "1.8m" - the single most discriminating thing a customer
# says about a board, and the thing the old search threw away first.
_SIZE_RE = re.compile(r"(?<![\d.])(\d+\.\d+)\s*m?(?![\d.])|(?<![\d.])(\d+)\s*m\b", re.IGNORECASE)

# Options are for a customer to read, not a catalogue dump. Ranges stay
# few enough to scan on a phone; a range's colours are all shown, because
# leaving one out would read as "not available in that colour".
_MAX_RANGE_OPTIONS = 6
_MAX_COLOUR_OPTIONS = 12

# Words that say "I want boards" rather than which ones. Used to filter
# (see _is_board_product), never to rank.
_CATEGORY_WORDS = frozenset({"decking", "deck", "board", "boards"})

# "Standard" describes a board rather than naming one: no catalogue title
# contains it, so sending it to Shopify's every-word title search made
# "standard 3.6m board" - the tool description's own example phrase - find
# nothing. The knowledge base defines the standard board as exactly the
# one quoted by the standard_2_per_m2 rule, so that is what it matches:
# the product's own quote_rule metafield, not a guess from its title.
_STANDARD_WORD = "standard"
_STANDARD_RULE = "standard_2_per_m2"

# " · " separates what is sent from what is only shown - see
# ProductOption.choice and storefront-widget/src/options.ts.
_CHOICE_SEPARATOR = " · "


def _size_token(text: str) -> str | None:
    """The first board length in some text, normalised to "3.6m"."""
    # A decimal counts with or without its "m": customers type "premiumboard
    # 3.6" as readily as "3.6m", and a bare "3.6" meant nothing at all -
    # reported from a real session. A whole number still needs the "m",
    # or "pack of 100" would be read as a hundred-metre board.
    match = _SIZE_RE.search(text)
    if not match:
        return None
    return f"{match.group(1) or match.group(2)}m"


# What customers call something, mapped to the word the catalogue uses.
# The knowledge base itself says "flower wall"; every title says "Floral".
_SEARCH_ALIASES = {"flower": "floral", "flowers": "floral"}


def _singular(word: str) -> str:
    """ "panels" -> "panel". Shopify's title search matches whole words, so
    a plural never finds a singular title - "living wall panels" found no
    living wall panel at all, and the floral ones only because "Panels"
    appears in their descriptions. Only a plain trailing "s": "grass" and
    "glass" keep theirs, and a singular still prefix-matches a plural
    title through the search's own wildcard."""
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _words(text: str) -> set[str]:
    return {
        word.strip(".")
        for word in re.sub(r"[^a-z0-9.]+", " ", text.lower()).split()
        if word.strip(".") and word.strip(".") not in _IGNORED_WORDS
    }


def _range_name(title: str) -> str:
    """The title without its colour: the range a colour belongs to.

    This catalogue mostly sells a colour as its own product, so "PremiumBoard
    Enhanced Grain Decking 3.6m" is eight products that differ only in
    their last segment. Strips one trailing colour - bracketed
    ("... - 4.8m - [Black]") or after a final " - " - but never a segment
    containing a digit, so "... Decking Board - 3.6m" keeps its length.
    """
    stripped = title.strip()
    bracketed = re.search(r"\s*-?\s*\[[^\]]*\]\s*$", stripped)
    if bracketed:
        return stripped[: bracketed.start()].rstrip(" -")
    head, separator, tail = stripped.rpartition(" - ")
    if separator and head and not re.search(r"\d", tail):
        return head.strip()
    return stripped


def title_colour(title: str) -> str | None:
    """The colour a title names, by the same rule as _range_name - what
    that strips off. None for a title with no colour segment."""
    stripped = title.strip()
    colour = stripped[len(_range_name(stripped)) :].strip(" -[]")
    return colour or None


def _price(value: object) -> float | None:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _lowest_price(nodes: list[dict[str, Any]]) -> float | None:
    prices = [
        price
        for node in nodes
        for edge in node.get("variants", {}).get("edges", [])
        if (price := _price(edge["node"].get("price"))) is not None
    ]
    return min(prices) if prices else None


def _colour_count(nodes: list[dict[str, Any]]) -> int:
    """Colours come either as separate products or as variants of one."""
    if len(nodes) > 1:
        return len(nodes)
    return len(nodes[0].get("variants", {}).get("edges", [])) if nodes else 0


def _money(value: float) -> str:
    return f"£{value:,.2f}"


def _priced(value: float, nodes: list[dict[str, Any]]) -> str:
    """A price with its unit when the unit is not one board.

    The 4.8m board is sold only by the 98-board pallet, so an unlabelled
    "from £2,939.02" next to the 3.6m board's "from £29.98" reads as a
    board a hundred times the price. price_unit is the same metafield the
    quote itself reads.
    """
    specs = _specs_from_metafields(nodes[0])
    if (specs.price_unit or "").lower() == "pallet":
        per = f"{specs.boards_per_pallet}-board pallet" if specs.boards_per_pallet else "pallet"
        return f"{_money(value)} per {per}"
    return _money(value)


def _match_score(customer_words: set[str], title: str) -> tuple[int, int]:
    """How well a catalogue title answers what the customer actually said.

    Ranked on how many of the customer's own words appear, then on how few
    words the title adds that they never said. That second term is what
    separates the board they asked for from its neighbours: for "3.6m
    composite decking board" every one of

        LeafDeck Composite Decking Board - 3.6m
        LeafDeck Composite Decking Step Board - 3.6m - [Brown]
        LeafDeck Composite Wide Decking Step Board - 3.6m - [Anthracite]

    contains all four words the customer said, so matches alone cannot
    choose between them - but the first adds only "leafdeck" where the
    others add "step", "wide" and a colour.

    Returned so that a plain `sorted(..., reverse=True)` puts the best
    first.
    """
    title_words = _words(title)
    return len(customer_words & title_words), -len(title_words - customer_words)


class ShopifyProductPriceLookup(ProductPriceLookup):
    """Backs the get_product_price tool (pipeline/tools.py) - the live
    price/stock source the knowledge base's own content insists on (see
    build_knowledge_tools' docstring for why this couldn't be built
    earlier: no live source existed until this Shopify integration).

    NOTE: the Shopify credentials this project currently has configured
    are scoped to read_orders/read_fulfillments only, confirmed directly
    against a real token response - no read_products or read_inventory.
    This class's queries will fail with a permission error until that
    scope is added on the Shopify side (Dev Dashboard, not something this
    codebase can grant itself) - it fails gracefully when that happens
    (ShopifyGraphQLError propagates up through llm.py's existing
    tool-execution error handling, and the system prompt's own "if the
    tool can't find the product or fails" instruction covers it), it just
    won't ever succeed until then.
    """

    def __init__(self, client: ShopifyClient) -> None:
        self._client = client

    def get_product_by_reference(self, reference: str) -> ProductPriceResult:
        """Resolve a product the customer already chose - exactly, or not at all.

        get_decking_quote calls this instead of re-running a title search:
        a search re-derived from whatever free text the model happened to
        pass is how a quote for the 4.8m board ended up priced against the
        3.6m Black board (_search_phrases drops leading words until
        something matches, so "4.8m Woodgrain..." degrades to "Woodgrain
        Composite Decking Board"). Nothing here degrades.

        A reference is either the Shopify product id or the product's
        EXACT title, and accepting the title is not a convenience - it is
        what the model actually produces. Measured, not assumed: driving
        amazon.nova-lite-v1:0 through real quote conversations, it passed
        the title as the product_id on every single run ("3.6m Woodgrain
        Composite Decking Board - Anthracite"), and once a mangled
        "44320621526868" with the gid prefix stripped off. That matches
        this project's own documented experience of models corrupting
        opaque tool arguments. Titles round-trip intact; ids do not.

        The title match is exact (case- and whitespace-insensitive only),
        against a quoted-phrase Shopify search, and must resolve to
        exactly one product. A near-miss returns found=False so the caller
        re-offers the options - it never picks the closest thing.
        """
        reference = reference.strip()
        if reference.startswith(_PRODUCT_GID_PREFIX):
            data = self._client.graphql(_PRODUCT_BY_ID_QUERY, {"id": reference})
            node = data.get("product")
            if not isinstance(node, dict):
                return ProductPriceResult(found=False)
            # Searches are scoped by _ACTIVE_ONLY; a direct id lookup is
            # not, so it has to check for itself.
            if node.get("status") != "ACTIVE":
                return ProductPriceResult(found=False)
            return _product_result(node)

        wanted = _normalized_title(reference)
        for search_query in _exact_title_searches(reference):
            data = self._client.graphql(_PRODUCT_PRICE_QUERY, {"searchQuery": search_query})
            products = data["products"]
            assert isinstance(products, dict)
            matches = [
                edge["node"]
                for edge in products["edges"]
                if _normalized_title(str(edge["node"].get("title", ""))) == wanted
            ]
            if len(matches) == 1:
                return _product_result(matches[0])
            if len(matches) > 1:
                # Two catalogue titles that differ only in decoration. Refuse
                # rather than pick one - the whole point of pinning is that
                # the customer's choice is unambiguous.
                return ProductPriceResult(found=False)
        return ProductPriceResult(found=False)

    def get_product_price(self, product_name: str) -> ProductPriceResult:
        normalized_name = product_name.lower()
        asks_accessory = any(
            word in normalized_name
            # "step" too: asking for step boards is asking for the thing the
            # board filter below exists to exclude, so it filtered out the
            # very product asked for and the customer heard "couldn't find a
            # matching product" instead of why step boards are quoted
            # separately. Found by live testing on the storefront.
            for word in ("clip", "screw", "fixing", "starter", "trim", "rail", "post", "step")
        )
        board_request = not asks_accessory and bool(
            re.search(r"\b(?:decking|board|boards|panel|panels)\b", product_name, re.I)
        )
        # Read from what the customer actually said, NOT from the phrase
        # the ladder below is currently trying. _search_phrases drops
        # leading words until something matches, and the length is usually
        # the first word - so "3.6m composite decking board" degrades to
        # "composite decking board", which matches the 4.8m boards. That
        # is a real reported bug, not a hypothetical: the assistant
        # answered a question about 3.6m boards with the 4.8m range.
        size = _size_token(product_name)

        # Shopify's title search requires EVERY word, so the words that only
        # say "boards please" have to come out before it too - not just out
        # of the ranking. "PremiumBoard Weathered 3.6m - Driftwood" does not
        # contain "decking", so title:*premiumboard decking* never returned it
        # and no ranking afterwards could bring it back.
        words = [word.lower().strip(".,!?") for word in product_name.split()]
        # Read from the customer's own words, not the search phrase built
        # below - which leaves "standard" out precisely because no title
        # contains it.
        wants_standard = _STANDARD_WORD in words
        searchable = [_singular(word) for word in words if word != _STANDARD_WORD]
        if board_request:
            # Only while something discriminating is left: "standard board"
            # still has to search for SOMETHING, and "board" is it.
            specific = [word for word in searchable if word not in _CATEGORY_WORDS]
            if specific:
                searchable = specific
        search_name = " ".join(searchable) or product_name
        # Dropping "decking" from the search would let cladding boards in
        # ("LeafClad Woodgrain Composite Cladding Board - 3.6m" is a 3.6m
        # composite board), so a request that said decking excludes them
        # explicitly instead.
        exclude = (
            ("cladding", "fence", "fencing")
            if re.search(r"\bdeck(?:ing)?\b", product_name, re.I)
            else ()
        )
        # At each level, the customer's own words first and then the
        # catalogue's word for the same thing - so an alias never displaces
        # a real match, but is tried before a word is dropped: dropping
        # "flower" first turned "flower wall panels" into every wall panel.
        aliased = " ".join(_SEARCH_ALIASES.get(word, word) for word in search_name.split())
        phrases = [
            phrase
            for pair in zip(_search_phrases(search_name), _search_phrases(aliased), strict=True)
            for phrase in pair
        ]
        for phrase in dict.fromkeys(phrases):
            result = self._search(
                phrase,
                board_request=board_request,
                size=size,
                exclude=exclude,
                wants_standard=wants_standard,
            )
            if result.found:
                return result
        return ProductPriceResult(found=False)

    def _search(
        self,
        phrase: str,
        board_request: bool = False,
        size: str | None = None,
        exclude: tuple[str, ...] = (),
        wants_standard: bool = False,
    ) -> ProductPriceResult:
        """Search, then choose deterministically rather than trusting order.

        Shopify's own ordering is not relevance for these titles - measured
        against the live store, `title:*3.6m composite decking board*`
        returns the step boards first and the board itself 17th, and
        `sortKey: RELEVANCE` is no better. So everything that matches is
        fetched and ranked here instead.
        """
        data = self._client.graphql(
            _PRODUCT_PRICE_QUERY, {"searchQuery": f"{_ACTIVE_ONLY} AND title:*{phrase}*"}
        )
        products = data["products"]
        assert isinstance(products, dict)
        edges = products["edges"]
        assert isinstance(edges, list)

        nodes = [edge["node"] for edge in edges if edge["node"].get("title")]
        if board_request:
            nodes = [node for node in nodes if _is_board_product(str(node["title"]))]
        if exclude:
            nodes = [
                node
                for node in nodes
                if not any(word in str(node["title"]).lower() for word in exclude)
            ]
        if size is not None:
            # A length the customer gave is a requirement, not a hint.
            # Returning a different length is worse than finding nothing,
            # because nothing downstream ever questions it again.
            nodes = [node for node in nodes if _size_token(str(node["title"])) == size]
        if not nodes:
            return ProductPriceResult(found=False)

        customer_words = _words(phrase) | ({size} if size else set())
        if board_request:
            # Once the filter above has limited this to boards, the words
            # that asked for boards have done their job and must not also
            # rank them: "PremiumBoard Weathered 3.6m - Driftwood" is decking
            # but does not say so in its title, so "premiumboard decking" used
            # to find only Enhanced Grain.
            customer_words -= _CATEGORY_WORDS
        customer_words.discard(_STANDARD_WORD)

        def matched(node: dict[str, Any]) -> int:
            score = _match_score(customer_words, str(node["title"]))[0]
            if wants_standard and _specs_from_metafields(node).quote_rule == _STANDARD_RULE:
                score += 1
            return score

        # Relevance is how many of the customer's words a title contains -
        # and nothing else. The old tie-break, fewest words the title adds,
        # measured the length of colour NAMES: for "premiumboard 3.6" it
        # offered only Weathered, because "Weathered" plus "Driftwood" is
        # shorter than "Enhanced Grain Decking" plus "Antique Oak".
        # Reported from a real session.
        best = max(matched(node) for node in nodes)
        relevant: list[dict[str, Any]] = []
        seen: set[str] = set()
        for node in nodes:
            # Deduplicated by title: the copied production catalogue left
            # 35 pairs of ACTIVE products with identical titles, which
            # would otherwise be offered twice.
            key = _normalized_title(str(node["title"]))
            if matched(node) == best and key not in seen:
                seen.add(key)
                relevant.append(node)

        ranges: dict[str, list[dict[str, Any]]] = {}
        for node in relevant:
            ranges.setdefault(_range_name(str(node["title"])), []).append(node)

        if len(ranges) == 1:
            members = sorted(next(iter(ranges.values())), key=lambda node: str(node["title"]))
            result = _product_result(members[0])
            if not result.found or len(members) == 1:
                return result
            options = [
                ProductOption(
                    product_id=str(node["id"]),
                    title=str(node["title"]),
                    choice=str(node["title"])
                    + (
                        f"{_CHOICE_SEPARATOR}{_priced(price, [node])}"
                        if (price := _lowest_price([node])) is not None
                        else ""
                    ),
                )
                for node in members[:_MAX_COLOUR_OPTIONS]
                if node.get("id")
            ]
            return replace(result, product_options=options if len(options) > 1 else None)

        # Several ranges: offer the ranges, closest name first (the plain
        # board ahead of the wide one), and let the customer pick a range
        # before any colours. Seventeen near-identical titles in one list is
        # not something a customer can scan on a phone.
        ordered = sorted(
            ranges.items(),
            # fewest words the customer didn't say first, then alphabetical
            key=lambda item: (-_match_score(customer_words, item[0])[1], item[0]),
        )
        options = []
        for name, members in ordered[:_MAX_RANGE_OPTIONS]:
            details = []
            colours = _colour_count(members)
            if colours > 1:
                details.append(f"{colours} colours")
            price = _lowest_price(members)
            if price is not None:
                priced = _priced(price, members)
                details.append(f"from {priced}" if colours > 1 else priced)
            options.append(
                ProductOption(
                    product_id=str(members[0].get("id") or ""),
                    title=name,
                    choice=_CHOICE_SEPARATOR.join([name, *details]),
                    kind="range",
                )
            )
        result = _product_result(ordered[0][1][0])
        if not result.found:
            return result
        return replace(result, product_options=options)


_PRODUCT_GID_PREFIX = "gid://shopify/Product/"


# How many leading words of a title the fallback search uses. Titles carry
# their decoration at the END ("... - 3.6m - [Anthracite]"), so the opening
# words are the stable, searchable part.
_TITLE_SEARCH_WORDS = 4


def _normalized_title(title: str) -> str:
    """Compare titles on their words and numbers, ignoring decoration.

    Measured against amazon.nova-lite-v1:0, not assumed: asked to copy a
    title "character for character", it returns
    "LeafDeck Composite Wide Decking Board - 3.6m - Anthracite" for a
    catalogue title of "... - 3.6m - [Anthracite]". Square brackets are
    exactly the kind of decoration a model tidies away, so requiring them
    byte-for-byte rejected a correct pick.

    Every word and number must still match: "... - 3.6m - Anthracite"
    matches only the Anthracite product, never Brown, never the 4.8m one.
    """
    return " ".join(re.sub(r"[^a-z0-9]+", " ", title.lower()).split())


def _exact_title_searches(reference: str) -> list[str]:
    """Searches to try, most precise first.

    The quoted phrase is exact but brittle - confirmed against the live
    store that a bracket-stripped title returns zero hits, because Shopify
    matches the phrase literally. The fallback searches the title's opening
    words instead and lets _normalized_title decide, so a tidied-up title
    still resolves without ever loosening what counts as a match.
    """
    escaped = reference.replace('"', '\\"')
    searches = [f'{_ACTIVE_ONLY} AND title:"{escaped}"']
    leading = " ".join(reference.split()[:_TITLE_SEARCH_WORDS])
    if leading and leading != reference:
        searches.append(f"{_ACTIVE_ONLY} AND title:*{leading}*")
    return searches


def _specs_from_metafields(node: dict[str, Any]) -> ProductSpecs:
    """Read the greenleaf.* metafields into ProductSpecs.

    A malformed number is dropped rather than defaulted: a missing value
    makes the quote refuse (see material_calculator), whereas a silently
    coerced 0 would be a wrong number presented as a real one.
    """
    edges = node.get("metafields", {}).get("edges", [])
    values = {
        edge["node"]["key"]: edge["node"]["value"]
        for edge in edges
        if isinstance(edge, dict) and edge.get("node", {}).get("key")
    }

    def _int(key: str) -> int | None:
        try:
            return int(values[key])
        except (KeyError, TypeError, ValueError):
            return None

    def _float(key: str) -> float | None:
        try:
            return float(values[key])
        except (KeyError, TypeError, ValueError):
            return None

    return ProductSpecs(
        quote_rule=values.get("quote_rule"),
        length_mm=_int("length_mm"),
        width_mm=_int("width_mm"),
        coverage_m2_per_board=_float("coverage_m2_per_board"),
        boards_per_pallet=_int("boards_per_pallet"),
        price_unit=values.get("price_unit"),
        # ";"-separated range names, e.g. "LeafDeck Composite Decking L
        # Trim - 3.6m;LeafDeck Composite Decking Bullnose Edge Trim - 2.2m".
        edge_trims=tuple(
            name.strip() for name in (values.get("edge_trims") or "").split(";") if name.strip()
        ),
        end_post=(values.get("end_post") or "").strip() or None,
        installation_guide_url=_https_url(values.get("installation_guide_url")),
    )


def _https_url(value: str | None) -> str | None:
    # It ends up as a link a customer clicks, so only a plain https URL is
    # passed on - never a javascript: or data: one typed into a metafield.
    value = (value or "").strip()
    return value if re.fullmatch(r"https://[^\s<>\"']+", value) else None


def _variants(node: dict[str, Any]) -> list[ProductVariant]:
    variants = []
    for edge in node.get("variants", {}).get("edges", []):
        raw = edge["node"]
        variant_id = raw.get("legacyResourceId")
        quantity = raw.get("inventoryQuantity")
        variants.append(
            ProductVariant(
                variant_id=str(variant_id) if variant_id else None,
                title=str(raw.get("title") or ""),
                sku=raw.get("sku"),
                # Greenleaf Gardens keeps its order code in Shopify's barcode
                # field (the brief, section 4). Kept exactly as stored: it
                # is a code with letters and leading zeros, never a number.
                order_code=(raw.get("barcode") or "").strip() or None,
                price_gbp=raw.get("price"),
                in_stock=(quantity > 0) if isinstance(quantity, int) else None,
            )
        )
    return variants


def _product_result(node: dict[str, Any]) -> ProductPriceResult:
    variants = _variants(node)
    if not variants:
        return ProductPriceResult(found=False)
    # The first variant's price and id stay on the result for the
    # single-variant case, which is most of this catalogue. A product with
    # a real choice must NOT be quoted off them - _get_decking_quote
    # refuses until a variant is named.
    first = variants[0]
    return ProductPriceResult(
        found=True,
        product_id=str(node["id"]) if node.get("id") else None,
        product_title=node.get("title"),
        variant_id=first.variant_id,
        price_gbp=first.price_gbp,
        in_stock=first.in_stock,
        specs=_specs_from_metafields(node),
        variants=variants,
        # Only a product actually published to the online store has a page
        # to link to - onlineStoreUrl is null otherwise. The handle rather
        # than that URL, so the storefront builds the link on whatever
        # domain the customer is on (the myshopify one here, the real one
        # in production).
        product_handle=node.get("handle") if node.get("onlineStoreUrl") else None,
    )


def _is_board_product(title: str) -> bool:
    normalized = title.lower()
    accessory_words = (
        "clip",
        "screw",
        "fixing",
        "fastener",
        "starter",
        "step",
        "trim",
        "rail",
        "post",
        "tape",
        "tool",
        # A sample cannot be quoted by the square metre, and at £0.00 it
        # ranked first for a plain "decking" - offering it was a dead end.
        "sample",
    )
    # "decking" counts as a board: no PremiumBoard title contains "board" or
    # "panel" ("PremiumBoard Enhanced Grain Decking 3.6m - Jarrah"), so asking
    # for PremiumBoard decking filtered out every PremiumBoard product. "tape"
    # and "tool" joined the accessories because "LeafDeck Composite Decking
    # Joist Tape" would otherwise now pass as a board.
    return ("board" in normalized or "panel" in normalized or "decking" in normalized) and not any(
        word in normalized for word in accessory_words
    )
