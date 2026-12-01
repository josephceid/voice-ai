import logging
import re
from dataclasses import dataclass, field, replace
from typing import Any

from material_calculator import ProductSpecs
from shopify import shopify

logger = logging.getLogger(__name__)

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

_PRODUCT_SEARCH_QUERY = (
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

_PRODUCT_GID_PREFIX = "gid://shopify/Product/"
# Drafts and archived products are returned by default and must never be quoted.
_ACTIVE_ONLY = "status:active"
_MAX_SEARCH_ATTEMPTS = 8
_MIN_SEARCH_WORDS = 2
_MAX_RANGE_OPTIONS = 6
_MAX_COLOUR_OPTIONS = 12
_TITLE_SEARCH_WORDS = 4
CHOICE_SEPARATOR = " · "
_IGNORED_WORDS = frozenset(
    {"the", "a", "an", "of", "for", "and", "my", "our", "please", "some", "need", "want"}
)
_CATEGORY_WORDS = frozenset({"decking", "deck", "board", "boards"})
_STANDARD_WORD = "standard"
_STANDARD_RULE = "standard_2_per_m2"
_SEARCH_ALIASES = {"flower": "floral", "flowers": "floral"}
_SIZE_RE = re.compile(r"(?<![\d.])(\d+\.\d+)\s*m?(?![\d.])|(?<![\d.])(\d+)\s*m\b", re.IGNORECASE)


@dataclass
class ProductOption:
    product_id: str
    title: str
    # "<title> · <detail>" - the storefront sends back only the part before " · ".
    choice: str | None = None
    # "range" (a group of colours, pick one to see them) or "product".
    kind: str = "product"
    # The retail price, kept out of `choice` so a trade session can leave it off.
    price_detail: str | None = None


@dataclass
class ProductVariant:
    variant_id: str | None
    title: str
    sku: str | None = None
    price_gbp: str | None = None
    in_stock: bool | None = None
    order_code: str | None = None


@dataclass
class ProductResult:
    found: bool
    product_id: str | None = None
    product_title: str | None = None
    variant_id: str | None = None
    price_gbp: str | None = None
    in_stock: bool | None = None
    product_options: list[ProductOption] | None = None
    specs: ProductSpecs | None = None
    variants: list[ProductVariant] = field(default_factory=list)
    product_handle: str | None = None


def find_product(product_name: str) -> ProductResult:
    """Search the catalogue for what the customer described."""
    normalized_name = product_name.lower()
    asks_accessory = any(
        word in normalized_name
        for word in ("clip", "screw", "fixing", "starter", "trim", "rail", "post", "step")
    )
    board_request = not asks_accessory and bool(
        re.search(r"\b(?:decking|board|boards|panel|panels)\b", product_name, re.I)
    )
    # Read from the customer's words, not the narrowed search phrase, which
    # usually drops the length first.
    size = _size_token(product_name)

    words = [word.lower().strip(".,!?") for word in product_name.split()]
    wants_standard = _STANDARD_WORD in words
    searchable = [_singular(word) for word in words if word != _STANDARD_WORD]
    if board_request:
        specific = [word for word in searchable if word not in _CATEGORY_WORDS]
        if specific:
            searchable = specific
    search_name = " ".join(searchable) or product_name
    exclude = (
        ("cladding", "fence", "fencing")
        if re.search(r"\bdeck(?:ing)?\b", product_name, re.I)
        else ()
    )
    aliased = " ".join(_SEARCH_ALIASES.get(word, word) for word in search_name.split())
    phrases = [
        phrase
        for pair in zip(_search_phrases(search_name), _search_phrases(aliased), strict=True)
        for phrase in pair
    ]
    for phrase in dict.fromkeys(phrases):
        logger.info("Searching products for: %s", phrase)
        result = _search(
            phrase,
            board_request=board_request,
            size=size,
            exclude=exclude,
            wants_standard=wants_standard,
        )
        if result.found:
            return result
    return ProductResult(found=False)


def get_product_by_reference(reference: str) -> ProductResult:
    """Resolve a product the customer already chose, by its exact title or id.

    Never falls back to the closest match - a near miss is not found.
    """
    reference = reference.strip()
    if reference.startswith(_PRODUCT_GID_PREFIX):
        data = shopify().graphql(_PRODUCT_BY_ID_QUERY, {"id": reference})
        node = data.get("product")
        if not isinstance(node, dict) or node.get("status") != "ACTIVE":
            return ProductResult(found=False)
        return _product_result(node)

    wanted = _normalized_title(reference)
    for search_query in _exact_title_searches(reference):
        data = shopify().graphql(_PRODUCT_SEARCH_QUERY, {"searchQuery": search_query})
        matches = [
            edge["node"]
            for edge in data["products"]["edges"]
            if _normalized_title(str(edge["node"].get("title", ""))) == wanted
        ]
        logger.info("Exact title search %r matched %d products", search_query, len(matches))
        if len(matches) == 1:
            return _product_result(matches[0])
        if len(matches) > 1:
            return ProductResult(found=False)
    return ProductResult(found=False)


def _search(
    phrase: str,
    board_request: bool = False,
    size: str | None = None,
    exclude: tuple[str, ...] = (),
    wants_standard: bool = False,
) -> ProductResult:
    data = shopify().graphql(
        _PRODUCT_SEARCH_QUERY, {"searchQuery": f"{_ACTIVE_ONLY} AND title:*{phrase}*"}
    )
    nodes = [edge["node"] for edge in data["products"]["edges"] if edge["node"].get("title")]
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
        nodes = [node for node in nodes if _size_token(str(node["title"])) == size]
    if not nodes:
        return ProductResult(found=False)

    customer_words = _words(phrase) | ({size} if size else set())
    if board_request:
        customer_words -= _CATEGORY_WORDS
    customer_words.discard(_STANDARD_WORD)

    def matched(node: dict[str, Any]) -> int:
        score = _match_score(customer_words, str(node["title"]))[0]
        if wants_standard and _specs_from_metafields(node).quote_rule == _STANDARD_RULE:
            score += 1
        return score

    best = max(matched(node) for node in nodes)
    relevant: list[dict[str, Any]] = []
    seen: set[str] = set()
    for node in nodes:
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
                price_detail=(
                    _priced(price, [node]) if (price := _lowest_price([node])) is not None else None
                ),
            )
            for node in members[:_MAX_COLOUR_OPTIONS]
            if node.get("id")
        ]
        return replace(result, product_options=options if len(options) > 1 else None)

    # Several ranges: offer the ranges first, closest name first.
    ordered = sorted(
        ranges.items(),
        key=lambda item: (-_match_score(customer_words, item[0])[1], item[0]),
    )
    options = []
    for name, members in ordered[:_MAX_RANGE_OPTIONS]:
        details = []
        colours = _colour_count(members)
        if colours > 1:
            details.append(f"{colours} colours")
        price = _lowest_price(members)
        price_detail = None
        if price is not None:
            priced = _priced(price, members)
            price_detail = f"from {priced}" if colours > 1 else priced
        options.append(
            ProductOption(
                product_id=str(members[0].get("id") or ""),
                title=name,
                choice=CHOICE_SEPARATOR.join([name, *details]),
                kind="range",
                price_detail=price_detail,
            )
        )
    result = _product_result(ordered[0][1][0])
    if not result.found:
        return result
    return replace(result, product_options=options)


def _search_phrases(product_name: str) -> list[str]:
    """Progressively shorter searches, dropping words from the front."""
    words = product_name.split()
    phrases = []
    for start in range(len(words)):
        remaining = words[start:]
        if len(remaining) < _MIN_SEARCH_WORDS:
            break
        phrases.append(" ".join(remaining))
        if len(phrases) >= _MAX_SEARCH_ATTEMPTS:
            break
    return phrases or ([product_name] if product_name.strip() else [])


def _size_token(text: str) -> str | None:
    match = _SIZE_RE.search(text)
    if not match:
        return None
    return f"{match.group(1) or match.group(2)}m"


def _singular(word: str) -> str:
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
    """The title without its trailing colour."""
    stripped = title.strip()
    bracketed = re.search(r"\s*-?\s*\[[^\]]*\]\s*$", stripped)
    if bracketed:
        return stripped[: bracketed.start()].rstrip(" -")
    head, separator, tail = stripped.rpartition(" - ")
    if separator and head and not re.search(r"\d", tail):
        return head.strip()
    return stripped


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
    if len(nodes) > 1:
        return len(nodes)
    return len(nodes[0].get("variants", {}).get("edges", [])) if nodes else 0


def _priced(value: float, nodes: list[dict[str, Any]]) -> str:
    specs = _specs_from_metafields(nodes[0])
    if (specs.price_unit or "").lower() == "pallet":
        per = f"{specs.boards_per_pallet}-board pallet" if specs.boards_per_pallet else "pallet"
        return f"£{value:,.2f} per {per}"
    return f"£{value:,.2f}"


def _match_score(customer_words: set[str], title: str) -> tuple[int, int]:
    title_words = _words(title)
    return len(customer_words & title_words), -len(title_words - customer_words)


def _normalized_title(title: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", title.lower()).split())


def _exact_title_searches(reference: str) -> list[str]:
    escaped = reference.replace('"', '\\"')
    searches = [f'{_ACTIVE_ONLY} AND title:"{escaped}"']
    leading = " ".join(reference.split()[:_TITLE_SEARCH_WORDS])
    if leading and leading != reference:
        searches.append(f"{_ACTIVE_ONLY} AND title:*{leading}*")
    return searches


def _specs_from_metafields(node: dict[str, Any]) -> ProductSpecs:
    values = {
        edge["node"]["key"]: edge["node"]["value"]
        for edge in node.get("metafields", {}).get("edges", [])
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
        edge_trims=tuple(
            name.strip() for name in (values.get("edge_trims") or "").split(";") if name.strip()
        ),
        end_post=(values.get("end_post") or "").strip() or None,
        installation_guide_url=_https_url(values.get("installation_guide_url")),
    )


def _https_url(value: str | None) -> str | None:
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
                order_code=(raw.get("barcode") or "").strip() or None,
                price_gbp=raw.get("price"),
                in_stock=(quantity > 0) if isinstance(quantity, int) else None,
            )
        )
    return variants


def _product_result(node: dict[str, Any]) -> ProductResult:
    variants = _variants(node)
    if not variants:
        return ProductResult(found=False)
    first = variants[0]
    return ProductResult(
        found=True,
        product_id=str(node["id"]) if node.get("id") else None,
        product_title=node.get("title"),
        variant_id=first.variant_id,
        price_gbp=first.price_gbp,
        in_stock=first.in_stock,
        specs=_specs_from_metafields(node),
        variants=variants,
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
        "sample",
    )
    return ("board" in normalized or "panel" in normalized or "decking" in normalized) and not any(
        word in normalized for word in accessory_words
    )
