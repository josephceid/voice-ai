"""Domain tools the order-status assistant's system prompt (main.py) can
call mid-turn (see pipeline/tool_spec.py's ToolSpec).

Unlike stt.py/tts.py/llm.py, these aren't swappable AWS-backed pipeline
infra - they're this assistant's actual business logic (order lookup,
tracking email, callback logging). Kept alongside the other pipeline/
modules for layout consistency, not because they share that module's
"one AWS-backed implementation behind an ABC" shape.
"""

import hashlib
import json
import logging
import re
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal

from voice_ai.logging_utils import log_with_fields
from voice_ai.pipeline.call_control import CallTerminator
from voice_ai.pipeline.knowledge_base import KnowledgeBaseSearch
from voice_ai.pipeline.material_calculator import (
    ProductSpecs,
    calculate_material_quantity,
)
from voice_ai.pipeline.session import SessionStore
from voice_ai.pipeline.tool_spec import ToolSpec

logger = logging.getLogger(__name__)


def _spoken_date(iso_date: str | None, today: date | None = None) -> str | None:
    """ "2026-09-08" -> "8 September", because the model reads anything
    numeric out literally. Fixed here rather than in the prompt for the same
    reason get_order_status echoes back the order number it looked up: give
    the model the words to say instead of a machine value to interpret.

    Two real observations drove the format, in order. The ISO string itself
    was read as "two zero two six September eighth". Rewriting it as
    "8 September 2026" fixed the ordering but the year still came out as
    "two zero two six", so the year is dropped whenever it is the current
    one - which for a ship date is nearly always. An older date keeps its
    year and will still be read digit by digit; that is accepted, since
    "shipped in 2024" is worth saying awkwardly rather than not at all.

    Anything that isn't a plain ISO date is passed through untouched: the
    field comes from Shopify's createdAt, so a format change should degrade
    to the old behaviour, not raise mid-call."""
    if not iso_date:
        return iso_date
    try:
        parsed = datetime.strptime(iso_date, "%Y-%m-%d").date()
    except ValueError:
        return iso_date
    if parsed.year == (today or date.today()).year:
        return parsed.strftime("%-d %B")
    return parsed.strftime("%-d %B %Y")


def _spoken_datetime(iso_datetime: str | None, today: date | None = None) -> str | None:
    """Ship24's ISO-8601 timestamp ("2026-09-07T09:30:26Z") -> "7 September" -
    same reasoning and year-dropping rule as _spoken_date above, just a
    different parser because the source format differs (Shopify's bare
    createdAt date vs Ship24's full datetime-with-Z timestamp), not
    because the underlying goal does: give the model words to relay,
    never a machine value to parse and reformat itself.

    Time-of-day is deliberately dropped, not just the year - a customer
    asking whether their order has arrived cares which day, and a bare
    "7 September" reads as a complete, confident answer; matches
    shipped_date's own precedent exactly (that field never had a time
    component to begin with).

    Added after a real, live-caught incident: a customer report showed
    the model correctly relaying delivered_date's actual value (right
    date, right order, confirmed directly against real Shopify/Ship24
    data - nothing was wrong with either) but ALSO appending an
    unprompted, entirely false disclaimer ("the delivered date you see
    is a placeholder") on two separate real orders in the same
    conversation. Not proven as the definite root cause from a single
    incident - but delivered_date/estimated_delivery_date were the only
    two date fields in this codebase's whole prompt surface still being
    handed to the model as a raw, unfamiliar-looking timestamp while
    shipped_date already got the friendly treatment; giving the model
    one less thing to parse and potentially doubt itself over is the
    same fix already proven for that field, applied consistently to the
    two that had been missing it. datetime.fromisoformat, not strptime
    with a fixed format string - confirmed directly on this project's
    pinned Python 3.12 to accept Ship24's real values both with and
    without fractional seconds, more forgiving of exactly the kind of
    minor format variance a third-party API is free to introduce
    without notice.
    """
    if not iso_datetime:
        return iso_datetime
    try:
        parsed = datetime.fromisoformat(iso_datetime).date()
    except ValueError:
        return iso_datetime
    if parsed.year == (today or date.today()).year:
        return parsed.strftime("%-d %B")
    return parsed.strftime("%-d %B %Y")


@dataclass
class OrderStatusResult:
    status: Literal["shipped", "processing", "not_found"]
    carrier: str | None = None
    shipped_date: str | None = None
    # Populated by ShopifyOrderLookup from the fulfillment's trackingInfo -
    # None for MockOrderLookup's test data and for anything not yet
    # shipped. This is what get_tracking_details (below) needs as input,
    # so a caller asking "where is it exactly" after get_order_status
    # reports shipped can get a live Ship24 answer without the caller
    # ever having to know or read out a tracking number themselves.
    tracking_number: str | None = None


class OrderLookup(ABC):
    @abstractmethod
    def get_order_status(self, order_number: str) -> OrderStatusResult: ...


class MockOrderLookup(OrderLookup):
    """Hardcoded test data - no real backend exists yet. Order 12345 ->
    shipped, 67890 -> processing, anything else -> not_found."""

    _ORDERS: dict[str, OrderStatusResult] = {
        "12345": OrderStatusResult(
            status="shipped", carrier="Royal Mail", shipped_date="2026-08-28"
        ),
        "67890": OrderStatusResult(status="processing"),
    }

    def get_order_status(self, order_number: str) -> OrderStatusResult:
        # Normalizes away STT/model formatting variance ("1 2 3 4 5",
        # "order 12345") that a literal string-keyed lookup would otherwise
        # miss - a real backend would presumably do its own normalization,
        # but there's no reason not to do it here too.
        digits = "".join(ch for ch in order_number if ch.isdigit())
        return self._ORDERS.get(digits, OrderStatusResult(status="not_found"))


@dataclass
class ProductOption:
    """One product the customer can choose between, with the id that pins
    that choice. get_decking_quote takes the id, so the customer's pick
    survives the round trip through the model intact."""

    product_id: str
    title: str
    # What the customer sees and taps: "<title> · <detail>". The storefront
    # sends only the part before " · " back, and shows the rest as a quiet
    # second line under the button. Built here, never by the model, so a
    # colour count or price in it is read off the catalogue.
    choice: str | None = None
    # "range" is a group of products that differ only in colour, offered so
    # the customer picks a range before wading through its colours;
    # "product" is one exact product. A range cannot be quoted - picking one
    # leads to its colours.
    kind: str = "product"


@dataclass
class ProductVariant:
    """One buyable variant - a colour, on this catalogue.

    The id is Shopify's numeric variant id, which is what the storefront
    cart takes; the sku is what TradePrice's B2B price list is keyed on.
    Price is per variant because it genuinely differs between them on
    some ranges.
    """

    # None only when the backend did not supply one. A price question is
    # still answerable without it; a cart offer is not, and chat/llm.py
    # withholds the basket card rather than offering something it cannot
    # add.
    variant_id: str | None
    title: str
    sku: str | None = None
    price_gbp: str | None = None
    in_stock: bool | None = None
    # The order code merchants order by, from Shopify's barcode field.
    order_code: str | None = None


@dataclass
class ProductPriceResult:
    found: bool
    product_id: str | None = None
    product_title: str | None = None
    # Shopify's numeric VARIANT id (legacyResourceId), which is what the
    # storefront's Ajax cart takes - not the product id above, and not a
    # gid. None from a lookup that doesn't read variants.
    variant_id: str | None = None
    price_gbp: str | None = None
    in_stock: bool | None = None
    # More than one title means the customer's description was broad. The
    # chat model can present these as choices instead of guessing which
    # Shopify product the customer meant.
    product_options: list[ProductOption] | None = None
    # The greenleaf.* metafields (see pipeline/material_calculator.py).
    # None from a lookup that doesn't read them - MockProductPriceLookup,
    # or a backend that isn't Shopify.
    specs: ProductSpecs | None = None
    # Every variant, in catalogue order. More than one means the customer
    # has a real choice to make and a quote must not be produced until
    # they have made it - see _get_decking_quote, which refuses in code
    # rather than leaving that to the prompt.
    variants: list[ProductVariant] = field(default_factory=list)
    # The product page's handle, when it is published to the online store.
    product_handle: str | None = None


class ProductPriceLookup(ABC):
    @abstractmethod
    def get_product_price(self, product_name: str) -> ProductPriceResult: ...

    @abstractmethod
    def get_product_by_reference(self, reference: str) -> ProductPriceResult:
        """Resolve a product the customer already picked, by its id or its
        exact title. Must never fall back to a fuzzy match."""


class MockProductPriceLookup(ProductPriceLookup):
    """Local dev/testing only - never wired into the live service. Unlike
    MockOrderLookup, this isn't a stopgap for "no real backend exists yet"
    - a real one (ShopifyProductPriceLookup, pipeline/shopify.py) exists
    and is what's actually wired in main.py. This class exists purely so
    build_knowledge_tools' tests and local dev don't need live Shopify
    credentials - see that docstring for why a mocked *live* price tool
    would be a real problem, which this avoids by never being reachable
    from a real call."""

    _PRODUCTS: dict[str, ProductPriceResult] = {
        "standard decking board": ProductPriceResult(
            found=True,
            product_id="gid://shopify/Product/1",
            product_title="Standard Decking Board",
            price_gbp="34.99",
            in_stock=True,
            specs=ProductSpecs(
                quote_rule="standard_2_per_m2", length_mm=3600, width_mm=145, price_unit="board"
            ),
        ),
    }

    def get_product_price(self, product_name: str) -> ProductPriceResult:
        return self._PRODUCTS.get(product_name.strip().lower(), ProductPriceResult(found=False))

    def get_product_by_reference(self, reference: str) -> ProductPriceResult:
        for product in self._PRODUCTS.values():
            if reference in (product.product_id, product.product_title):
                return product
        return ProductPriceResult(found=False)


@dataclass
class TrackingDetailsResult:
    found: bool
    # Ship24's own status vocabulary (see pipeline/ship24.py's module
    # docstring): info_received, in_transit, out_for_delivery,
    # failed_attempt, available_for_pickup, delivered, exception. Never
    # "pending" - that's Ship24's documented value for "no events yet, or
    # this tracking number can't be found", which this class reports as
    # found=False instead, matching the not_found shape callers already
    # expect from OrderStatusResult/ProductPriceResult.
    status_milestone: str | None = None
    latest_update: str | None = None  # raw text of the most recent event, e.g. "Arrived at Hub"
    location: str | None = None  # raw location text of the most recent event
    estimated_delivery_date: str | None = None
    # Only ever populated when status_milestone == "delivered" - the
    # ACTUAL date the parcel arrived (Ship24's statistics.timestamps
    # .deliveredDatetime), never an estimate. Deliberately a separate
    # field from estimated_delivery_date rather than reusing it once
    # delivered: that field is routinely null once a shipment has already
    # arrived (see pipeline/ship24.py's own comment on this - a real,
    # live-caught incident, not hypothetical), so the prompt needs an
    # unambiguous "this is the real delivery date" field, not a repurposed
    # estimate that happens to sometimes be present.
    delivered_date: str | None = None


class TrackingLookup(ABC):
    @abstractmethod
    def get_tracking_details(self, tracking_number: str) -> TrackingDetailsResult: ...


class MockTrackingLookup(TrackingLookup):
    """Local dev/testing only - same "no real backend exists yet" role
    MockOrderLookup plays for orders. Never wired into the live service -
    see main.py's build_call_handler(), which uses Ship24TrackingLookup."""

    _TRACKED: dict[str, TrackingDetailsResult] = {
        "VU111111111GB": TrackingDetailsResult(
            found=True,
            status_milestone="in_transit",
            latest_update="Departed regional facility",
            location="LONDON, UK",
            estimated_delivery_date="2026-09-06T18:00:00",
        ),
        # Exercises delivered_date locally - see this field's own comment
        # on TrackingDetailsResult for why it's separate from
        # estimated_delivery_date (which is null here, matching real
        # Ship24 behaviour once a parcel has actually arrived).
        "VU222222222GB": TrackingDetailsResult(
            found=True,
            status_milestone="delivered",
            latest_update="Delivered",
            location="LONDON, UK",
            delivered_date="2026-09-07T09:30:26Z",
        ),
    }

    def get_tracking_details(self, tracking_number: str) -> TrackingDetailsResult:
        return self._TRACKED.get(
            tracking_number.strip().upper(), TrackingDetailsResult(found=False)
        )


class TrackingEmailSender(ABC):
    @abstractmethod
    def send_tracking_email(self, order_number: str, call_id: str) -> None: ...


class LoggingTrackingEmailSender(TrackingEmailSender):
    """No SES setup exists yet (needs domain/sender verification first) -
    this just logs what would have been sent."""

    def send_tracking_email(self, order_number: str, call_id: str) -> None:
        log_with_fields(
            logger,
            logging.INFO,
            "Tracking email would be sent",
            call_id=call_id,
            order_number=order_number,
        )


def _request_id_for(reason: str) -> str:
    """Stable sort key for a callback, so the same call+reason is one row.

    A hash rather than the raw reason: reasons are free text built from
    caller-supplied values (product names, order numbers), and a DynamoDB
    sort key has both length and character constraints that free text has
    no obligation to respect.
    """
    return hashlib.sha256(reason.encode()).hexdigest()[:32]


@dataclass(frozen=True)
class CallbackPolicy:
    """Which of the bot's own outcomes become a callback - work for a person.

    The defaults are the phone agent's long-standing behaviour: every miss
    and every quote is logged, because a caller who hangs up leaves nothing
    else behind. The storefront chat turns two of them off, because there
    they made the team's queue a log of the bot's activity rather than a
    list of what needed a person:

    - a priced quote is a sales lead, not a support task - the portal works
      quote follow-ups out from the conversation itself, and closes one the
      moment the customer adds it to their basket;
    - an order or product that wasn't found is often a typo the customer
      corrects a turn later - whether the conversation still ended
      unresolved is the conversation review's call (chat/review.py), made
      once it is over.

    What stays on everywhere is a dead end the bot cannot get past and has
    told the customer the team will confirm: no verified quoting rule, no
    live price, a failed lookup. `on_team_follow_up` runs for those, which
    is how the chat widget knows to ask how to reach the customer.
    """

    log_quote_follow_ups: bool = True
    log_recoverable_misses: bool = True
    on_team_follow_up: Callable[[str], None] | None = None


# The phone agent's behaviour - and every caller that passes no policy.
DEFAULT_CALLBACK_POLICY = CallbackPolicy()


def _log_follow_up(
    callback_store: "CallbackStore",
    policy: CallbackPolicy,
    kind: Literal["quote", "recoverable", "dead_end"],
    *,
    call_id: str,
    reason: str,
    order_number: str | None,
) -> None:
    if kind == "quote" and not policy.log_quote_follow_ups:
        return
    if kind == "recoverable" and not policy.log_recoverable_misses:
        return
    callback_store.log_callback_request(call_id=call_id, reason=reason, order_number=order_number)
    if kind == "dead_end" and policy.on_team_follow_up is not None:
        try:
            policy.on_team_follow_up(call_id)
        except Exception:  # noqa: BLE001 - the customer's reply matters more
            logger.exception("Team follow-up hook failed")


class CallbackStore:
    """Logs callback requests to DynamoDB - see infra/infra/voice_infra_stack.py
    for the table (partition key call_id, sort key request_id).

    At most one row per (call, reason). One caller who needs calling back
    about one thing is one callback, however many times the code or the
    model asks for it to be logged - a human working the Escalations queue
    wants one entry to action, not a count of internal retries.

    Real incident this fixes: one caller asking about a missing order
    produced FOUR identical "order not found" rows. Three came from
    _get_order_status auto-logging on every not-found while the model
    retried the same lookup three times, and a fourth from the model
    calling log_callback_request itself - which SYSTEM_PROMPT explicitly
    tells it not to do for not-found (edit 3), precisely because the
    automatic logging already covers it. Deduplicating in the store fixes
    every one of those paths at once, rather than trying to stop each
    caller from over-reporting.
    """

    def __init__(self, table_name: str, region: str) -> None:
        import boto3

        self._table = boto3.resource("dynamodb", region_name=region).Table(table_name)

    def log_callback_request(
        self,
        call_id: str,
        reason: str,
        order_number: str | None,
        email: str | None = None,
    ) -> None:
        # Plain sync boto3 call, deliberately NOT asyncio.to_thread-wrapped
        # like SessionStore's methods: this is invoked from
        # the session's tool-dispatch thread (pipeline/speech_to_speech.py),
        # which is already off the asyncio event loop, unlike SessionStore
        # which is called directly from call_handler.py's async code.
        # Wrapping it would add nothing but run_in_executor overhead.
        #
        # The sort key is derived from the reason rather than being a
        # random UUID, which is what makes the write idempotent: a repeat
        # for the same call and reason targets the same item. The
        # condition then keeps the FIRST write and discards later ones,
        # which matters because the first is the one most likely to carry
        # a correct order number - later attempts are retries, and on a
        # real call the model's retry carried a corrupted number the first
        # had not.
        #
        # email is chat-only (voice already has caller_number from Twilio,
        # captured separately - see web/'s Cases page) - omitted from the
        # item entirely when absent, rather than stored as "" the way
        # order_number defaults, since the portal reads this field as
        # optional and "" would read as "asked and got nothing" rather
        # than "never asked/never had one to give."
        item: dict[str, Any] = {
            "call_id": call_id,
            "request_id": _request_id_for(reason),
            "requested_at": _iso(time.time()),
            "reason": reason,
            "order_number": order_number or "",
            "status": "pending",
        }
        if email:
            item["email"] = email
        try:
            self._table.put_item(
                Item=item,
                ConditionExpression="attribute_not_exists(request_id)",
            )
        except Exception as exc:  # noqa: BLE001 - see below
            # A ConditionalCheckFailedException here is the expected,
            # successful outcome of a duplicate: the callback is already
            # logged, so there is nothing to do. boto3 raises it as a
            # generic ClientError, and importing botocore purely to
            # narrow this exception is not worth it - anything else is
            # re-raised untouched.
            if type(exc).__name__ != "ConditionalCheckFailedException" and (
                "ConditionalCheckFailed" not in str(exc)
            ):
                raise
            log_with_fields(
                logger,
                logging.INFO,
                "Callback already logged for this call and reason, not duplicating",
                call_id=call_id,
                reason=reason,
            )


def build_order_status_tools(
    order_lookup: OrderLookup,
    email_sender: TrackingEmailSender,
    callback_store: CallbackStore,
    call_terminator: CallTerminator,
    tracking_lookup: TrackingLookup,
    session_store: SessionStore,
    merge_tracking_into_order_status: bool = False,
    callback_policy: CallbackPolicy = DEFAULT_CALLBACK_POLICY,
) -> list[ToolSpec]:
    """merge_tracking_into_order_status folds get_tracking_details into
    get_order_status's own result instead of exposing it as a second,
    separately-callable tool - see chat/handler.py's own call site for
    why chat needs this and chat/llm.py's module docstring for the real
    incident history that motivated it (three separate live bugs, all
    the same root shape: get_tracking_details is only ever meaningful
    right after a fresh, successful get_order_status, and a tool-calling
    model does not reliably chain two mandatory calls together - it
    kept treating the first call as "done" and skipping, or fabricating,
    the second).

    Deliberately NOT the default, and deliberately NOT applied
    unconditionally to both callers of this function - main.py (voice)
    keeps the two tools separate on purpose, not by oversight. Voice's
    own STATUS: shipped branch only calls get_tracking_details when the
    caller explicitly asks where their order is, which can be several
    turns after the initial shipped confirmation - a real, deliberate
    UX choice (a spoken call pays for every extra tool round trip in
    audible dead air, so a caller who never asks shouldn't wait on a
    Ship24 call they didn't want). Merging would make every single
    voice order-status check unconditionally pay for a live tracking
    lookup, which is a real behaviour change nobody asked for and this
    function has no business making silently. Chat's own prompt
    (chat/prompt.py) already made its tracking check unconditional and
    same-turn, which is exactly the design that turned "sometimes skips
    the second call" into a repeated, real, live-caught bug - merging
    is the correct fix for a problem chat's own design creates, not one
    voice's design has.
    """

    def _tracking_details_dict(tracking_number: str, call_id: str) -> dict[str, Any]:
        # Shared by both the merged (chat) and standalone (voice)
        # get_tracking_details paths below - same error handling and
        # result shape either way, just called synchronously here versus
        # exposed as its own tool.execute in the unmerged case.
        try:
            result = tracking_lookup.get_tracking_details(tracking_number)
        except Exception as exc:  # noqa: BLE001 - reported to the model, not swallowed
            # tracking_number included deliberately - a real incident
            # (chat/prompt.py's Edit 6) took a live reproduction against
            # Ship24 directly to diagnose, because this line didn't log
            # the value that was actually sent. Ship24 rejects a
            # malformed/corrupted tracking_number with a real 400 - if the
            # model ever passes a stale or wrong value again, this is what
            # makes it diagnosable from CloudWatch alone.
            log_with_fields(
                logger,
                logging.WARNING,
                "Tracking lookup failed",
                call_id=call_id,
                tracking_number=tracking_number,
                exception_type=type(exc).__name__,
                exception_str=str(exc),
            )
            return {"found": False, "error": f"lookup failed: {exc}"}
        return {
            "found": result.found,
            "status_milestone": result.status_milestone,
            "latest_update": result.latest_update,
            "location": result.location,
            # Spoken form, not Ship24's raw ISO-8601-with-time timestamp -
            # see _spoken_datetime's own docstring for why (mirrors
            # shipped_date's identical treatment below via _spoken_date).
            "estimated_delivery_date": _spoken_datetime(result.estimated_delivery_date),
            "delivered_date": _spoken_datetime(result.delivered_date),
        }

    def _get_tracking_details(input_: dict[str, Any], call_id: str) -> str:
        # Only reachable when merge_tracking_into_order_status is False -
        # see the tools list at the bottom of this function, which omits
        # this ToolSpec entirely otherwise. Deliberately does NOT log a
        # callback on failure - unlike _get_order_status/_get_product_price,
        # the caller's core need (order status) was already met by
        # get_order_status; live courier tracking is a bonus, so a
        # failure here should just fall back to "can't get that right
        # now" (SYSTEM_PROMPT), not escalate as if nothing could be
        # resolved.
        return json.dumps(_tracking_details_dict(input_["tracking_number"], call_id))

    def _get_order_status(input_: dict[str, Any], call_id: str) -> str:
        # Real incident: this had no try/except at all, so a Shopify failure
        # (confirmed live: an "app_not_installed" OAuth error - the custom
        # app had been uninstalled from the store) propagated to llm.py's
        # generic tool-error handler, which only logs status="error" with no
        # exception detail - the actual cause was only found by reproducing
        # the call locally against real Shopify, not from CloudWatch logs
        # alone. Matches the try/except shape already used by
        # _get_tracking_details/_get_product_price below: log the real
        # exception here so the next occurrence is diagnosable from logs
        # alone, and return a clean, distinguishable status the model can
        # act on (SYSTEM_PROMPT's "IF THE LOOKUP FAILS OR TIMES OUT")
        # instead of the generic "Tool execution failed: {exc}" string
        # llm.py's own handler would otherwise produce.
        try:
            result = order_lookup.get_order_status(input_["order_number"])
        except Exception as exc:  # noqa: BLE001 - reported to the model, not swallowed
            log_with_fields(
                logger,
                logging.WARNING,
                "Order status lookup failed",
                call_id=call_id,
                exception_type=type(exc).__name__,
                exception_str=str(exc),
            )
            return json.dumps({"status": "lookup_failed", "error": str(exc)})
        # Persisted regardless of outcome (shipped/processing/not_found) so
        # the customer portal's Calls page (web/) can show what a call was
        # about - deterministic, not left to the model, same reasoning as
        # the callback-logging below. Sync, not awaited: this closure runs
        # in the session's tool-dispatch thread (pipeline/speech_to_speech.py),
        # off the asyncio event loop - see SessionStore.record_order_lookup_sync.
        session_store.record_order_lookup_sync(
            call_id=call_id, order_number=input_["order_number"], outcome=result.status
        )
        tracking_fields: dict[str, Any] = {}
        if result.status == "shipped" and result.tracking_number:
            tracking_number = result.tracking_number
            if merge_tracking_into_order_status:
                # Synchronous, not fire-and-forget - the caller (chat)
                # needs this result immediately, in this exact call, not
                # "later, once the customer separately asks" the way
                # voice's own unmerged path below does. See this
                # function's own docstring for why the two callers want
                # genuinely different behaviour here, not just a
                # different code path to the same outcome.
                tracking_fields = _tracking_details_dict(tracking_number, call_id)
            else:
                # Fire-and-forget: Ship24 creates the Tracker for a number
                # as a side effect of its first lookup, and its own docs
                # say a brand-new number's first resolution can take "a
                # few seconds, up to a minute". Real incident, not
                # hypothetical: every get_tracking_details call logged in
                # the 48h before this was added failed (status_milestone:
                # pending) because each was that tracking number's
                # first-ever Ship24 query, arriving with zero head start
                # and hitting ship24.py's 10s timeout before Ship24
                # finished resolving it - confirmed by re-querying the
                # same tracking numbers directly hours later, which
                # succeeded instantly with real data (see ship24.py's own
                # comment on the "pending" branch). Voice's own caller
                # only asks for live tracking (if at all) several turns
                # after get_order_status already knows the tracking
                # number - this spends that idle time warming the tracker
                # in the background instead, so a *real*
                # get_tracking_details call later in the same
                # conversation is more likely to hit an already-resolved
                # tracker. Deliberately not awaited/joined, and errors are
                # swallowed here rather than surfaced to the model: this
                # is a best-effort optimization, not a requirement - a
                # failed pre-warm just leaves the real lookup no worse off
                # than before this existed. Costs one extra Ship24 API
                # call per shipped order regardless of whether the caller
                # ever asks for tracking - accepted given the alternative
                # measured a 100% failure rate on first-time real lookups;
                # revisit if Ship24 quota/cost becomes a constraint.
                def _prewarm_ship24_tracker() -> None:
                    try:
                        tracking_lookup.get_tracking_details(tracking_number)
                    except Exception as exc:  # noqa: BLE001 - best-effort, never propagated
                        log_with_fields(
                            logger,
                            logging.INFO,
                            "Ship24 tracker pre-warm failed (non-fatal)",
                            call_id=call_id,
                            exception_type=type(exc).__name__,
                            exception_str=str(exc),
                        )

                threading.Thread(target=_prewarm_ship24_tracker, daemon=True).start()
        if result.status == "not_found":
            # Deterministic, not left to the model to remember - same
            # reasoning as the material calculator (pipeline/
            # material_calculator.py): whether a callback actually gets
            # logged for a caller who couldn't be helped shouldn't depend
            # on the model correctly following a prose instruction every
            # time. Logs on every not_found call, not just a tracked
            # "second attempt" - the system prompt still asks the caller
            # to double-check and retries once, so a typo corrected on
            # retry costs one harmless extra callback-table entry, which
            # is a better failure mode than a genuinely-lost caller
            # silently getting no callback because the model skipped the
            # instruction. SYSTEM_PROMPT (main.py) no longer tells the
            # model to call log_callback_request for this outcome itself -
            # doing both would double-log.
            _log_follow_up(
                callback_store,
                callback_policy,
                "recoverable",
                call_id=call_id,
                reason="order not found",
                order_number=input_["order_number"],
            )
        return json.dumps(
            {
                # Echoed back deliberately, and it is the value that was
                # ACTUALLY looked up - which is not always the one the model
                # sent (see speech_to_speech.py's _unspoken_value_refusal,
                # which rewrites a garbled order number to what the caller
                # actually said). Real incident: a caller said "one zero
                # zero two", the lookup was corrected to 1002 and returned
                # the right order, and the assistant then told them "your
                # order number 10002 has been shipped" - still speaking its
                # own corrupted value, because nothing in the result gave
                # it the real one. Returning it closes that gap: the number
                # the model speaks now comes from the same place as the
                # answer it is reading out.
                "order_number": input_["order_number"],
                "status": result.status,
                "carrier": result.carrier,
                # Spoken form, not the ISO one Shopify returns - see
                # _spoken_date for the call that made this necessary.
                "shipped_date": _spoken_date(result.shipped_date),
                "tracking_number": result.tracking_number,
                # Empty dict (nothing added) unless merge_tracking_into_
                # order_status is True and this order is shipped - see
                # this function's own docstring. Merged in at the top
                # level rather than nested, so the model reads
                # delivered_date/estimated_delivery_date/etc. as plain
                # sibling fields of status/tracking_number, not a nested
                # object it has to know to look inside.
                **tracking_fields,
            }
        )

    def _send_tracking_email(input_: dict[str, Any], call_id: str) -> str:
        email_sender.send_tracking_email(input_["order_number"], call_id)
        return "tracking email queued"

    def _log_callback_request(input_: dict[str, Any], call_id: str) -> str:
        callback_store.log_callback_request(
            call_id=call_id,
            reason=input_["reason"],
            order_number=input_.get("order_number"),
            email=input_.get("email"),
        )
        return "callback request logged"

    def _end_call(input_: dict[str, Any], call_id: str) -> str:
        call_terminator.end_call(call_id)
        return "call ending"

    order_status_description = (
        "Look up the current status of a confirmed order number. Returns one of: "
        "shipped (with carrier, ship date, and tracking_number if available), "
        "processing, not_found, or lookup_failed (the lookup itself broke - "
        "different from not_found, see 'IF THE LOOKUP FAILS OR TIMES OUT')."
    )
    if merge_tracking_into_order_status:
        # Describes the enriched, merged shape - no separate
        # get_tracking_details tool exists in this mode at all, so the
        # model needs to know these fields arrive for free on THIS call.
        order_status_description += (
            " When shipped, this ALSO includes live courier tracking in the same "
            "result - found, status_milestone, latest_update, location, "
            "estimated_delivery_date, and delivered_date - with no separate tool "
            "call needed or available."
        )
    tools = [
        ToolSpec(
            name="get_order_status",
            description=order_status_description,
            input_schema={
                "type": "object",
                "properties": {
                    "order_number": {
                        "type": "string",
                        "description": "The customer's order number, confirmed with the caller",
                    }
                },
                "required": ["order_number"],
            },
            execute=_get_order_status,
            # See ToolSpec.confirm_field_not_in_last_message's own comment
            # for the real, twice-recurring incident this closes: refuses
            # this call outright (no code here even runs) if order_number
            # already appears in the caller's own last message - it can
            # only be a first statement or a correction then, never a
            # confirmation of an earlier read-back. chat/llm.py's module
            # docstring explains why this field is set here regardless of
            # merge_tracking_into_order_status, yet has no effect for
            # chat specifically - chat's own dispatch loop never reads it.
            confirm_field_not_in_last_message="order_number",
        ),
    ]
    if not merge_tracking_into_order_status:
        tools.append(
            ToolSpec(
                name="get_tracking_details",
                description=(
                    "Get the live courier tracking status for a shipped order - current "
                    "status, latest location/update, and estimated delivery date if the "
                    "courier has provided one. Only call this after get_order_status has "
                    "returned a non-null tracking_number for a shipped order. Can take a few "
                    "seconds - say you're checking before calling it. Returns found=false if "
                    "no live tracking data is available yet."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "tracking_number": {
                            "type": "string",
                            "description": "The tracking_number returned by get_order_status",
                        }
                    },
                    "required": ["tracking_number"],
                },
                execute=_get_tracking_details,
            )
        )
    tools += [
        ToolSpec(
            name="send_tracking_email",
            description=(
                "Send the caller an email with a tracking link for their shipped order, "
                "since exact delivery timing can't be given directly."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "order_number": {
                        "type": "string",
                        "description": "The order number to send a tracking link for",
                    }
                },
                "required": ["order_number"],
            },
            execute=_send_tracking_email,
        ),
        ToolSpec(
            name="log_callback_request",
            description=(
                "Log a callback request so the team can call the customer back. Use this "
                "whenever you can't resolve something directly - order not found after a "
                "retry, a tool failure, an off-topic request, or the caller asking for a human."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": (
                            "Short reason for the callback, e.g. 'order not found', "
                            "'lookup failed', 'caller requested a human', or a brief "
                            "description of an off-topic request"
                        ),
                    },
                    "order_number": {
                        "type": "string",
                        "description": "The order number if one was given, otherwise omit",
                    },
                    "email": {
                        "type": "string",
                        "description": (
                            "Customer's email, if you have already asked for and been given "
                            "one in this conversation - otherwise omit. Only relevant if your "
                            "prompt instructs you to collect one before logging."
                        ),
                    },
                },
                "required": ["reason"],
            },
            execute=_log_callback_request,
        ),
        ToolSpec(
            name="end_call",
            description=(
                "End the phone call. Call this ONLY as the very last action, after you "
                "have already said your complete closing/goodbye message to the caller - "
                "the call disconnects shortly after this runs, so don't say anything "
                "further afterward."
            ),
            input_schema={"type": "object", "properties": {}},
            execute=_end_call,
            # Nothing can usefully follow a hangup - see ToolSpec.terminal.
            terminal=True,
        ),
    ]
    return tools


def _normalize_variant(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def _pick_variant(
    variants: list[ProductVariant], wanted: str | None
) -> tuple[ProductVariant | None, str | None]:
    """(variant, error) - never a near-miss.

    A colour is the one thing on this catalogue where picking "the
    closest" puts the wrong physical product in someone's basket, and the
    variant titles are close enough to make that easy: Black, Anthracite,
    Ash, Brown, Teak and a "Sliver" that is the store's own typo for
    Silver. So an unmatched colour is re-offered rather than guessed, and
    "Silver" does not silently resolve to "Sliver".
    """
    if len(variants) <= 1:
        return (variants[0] if variants else None), None
    if not wanted or not wanted.strip():
        return None, "variant_required"
    target = _normalize_variant(wanted)
    for variant in variants:
        if _normalize_variant(variant.title) == target:
            return variant, None
    return None, "variant_not_matched"


def build_knowledge_tools(
    knowledge_base_search: KnowledgeBaseSearch,
    product_price_lookup: ProductPriceLookup,
    callback_store: CallbackStore,
    session_store: SessionStore,
    callback_policy: CallbackPolicy = DEFAULT_CALLBACK_POLICY,
) -> list[ToolSpec]:
    """Product/materials/policy tools, separate from build_order_status_tools
    above - kept as a sibling factory rather than folded into it so the two
    can be wired (and tested) independently of each other.

    get_product_price is backed by product_price_lookup, which must be a
    real live source (ShopifyProductPriceLookup in a real deployment, see
    main.py) - never a hardcoded/mocked implementation wired in here. The
    knowledge base's own source content (infra/knowledge_base/master_kb.txt)
    is explicit and repeated about this: `LIVE_PRICE_REQUIRED = TRUE`,
    "Never promise a price... from this file", "Do not use a stored
    knowledge-base price because prices and promotions can change." A
    mocked price - even flagged as mock data the way MockOrderLookup is -
    would look identical to live pricing once the model reads its return
    value. MockProductPriceLookup exists (above) for tests/local dev only,
    never for main.py's real wiring - don't "simplify" build_call_handler()
    to use it, that would silently reintroduce exactly the problem this
    was built to avoid.

    get_product_price logs a callback (via callback_store) automatically
    whenever a product can't be found or the lookup fails - deterministic,
    not left to the model to remember, same reasoning as
    build_order_status_tools' get_order_status. SYSTEM_PROMPT (main.py)
    doesn't separately instruct the model to call log_callback_request for
    a not-found price - that tool call still exists for every other
    escalation path (caller wants a human, off-topic requests, etc.), just
    not this one, to avoid double-logging.
    """

    def _get_decking_quote(input_: dict[str, Any], call_id: str) -> str:
        """Quote the product the customer actually chose, by its exact title.

        Two sources, neither of them guesswork (see
        pipeline/material_calculator.py's module docstring for the
        measured reasons): Shopify's greenleaf.* metafields supply the
        product's own measurements, and the knowledge base's calculation
        rule for that range - named by the product's own quote_rule
        metafield - supplies the maths. Anything missing refuses; nothing
        here falls back to dividing area by nominal board size.
        """
        reference = input_.get("product") or input_.get("product_id")
        if not isinstance(reference, str) or not reference.strip():
            return json.dumps(
                {
                    "quote_available": False,
                    "error": "product is required",
                    "reason": (
                        "Call get_product_price first and quote against the exact product "
                        "title it returned for the product the customer picked."
                    ),
                }
            )

        try:
            product = product_price_lookup.get_product_by_reference(reference.strip())
        except Exception as exc:  # noqa: BLE001 - reported to the model
            return json.dumps({"quote_available": False, "error": f"lookup failed: {exc}"})
        if not product.found:
            # Deliberately not a near-miss retry: re-offering the real
            # options is always better than quoting the closest-looking
            # product, which is the failure this whole path replaced.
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

        product_title = product.product_title or reference

        # Which colour, before any number is produced. Enforced here
        # rather than in the prompt because the failure is silent and
        # expensive: the cart offer carries a variant id, so quoting the
        # first variant would put Black in the basket of a customer who
        # asked for Anthracite.
        variant, variant_error = _pick_variant(
            product.variants, input_.get("variant") or input_.get("colour")
        )
        if variant_error is not None:
            choices = [v.title for v in product.variants]
            reason = (
                f"{product_title} comes in more than one colour. Ask the customer which one "
                f"they want and call this again with it."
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
                    "variant_options": choices,
                }
            )

        specs = product.specs or ProductSpecs()

        def measurement(key: str) -> float | None:
            value = input_.get(key)
            try:
                return float(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        runs = measurement("runs")
        quantity = calculate_material_quantity(
            product=product_title,
            specs=specs,
            area_m2=measurement("area_m2"),
            lineal_m=measurement("lineal_m"),
            width_m=measurement("width_m"),
            height_m=measurement("height_m"),
            # A count of runs: 1.5 of them is not a real answer, so it is
            # treated as not given and asked for again.
            runs=int(runs) if runs is not None and runs.is_integer() else None,
        )

        if quantity.missing_measure is not None:
            # A question to ask, not a gap in the catalogue - so no callback
            # is logged, unlike the refusals below.
            return json.dumps(
                {
                    "quote_available": False,
                    "product": product_title,
                    "needs": quantity.missing_measure,
                    "reason": quantity.coverage_note,
                }
            )

        if not quantity.verified:
            # Which metafields were actually present. Real incident: the
            # team added dimensions under the `custom` namespace with the
            # keys `length`/`width`, so every greenleaf.* field this
            # reads was empty and the quote refused with nothing in the
            # logs to say why.
            log_with_fields(
                logger,
                logging.INFO,
                "Quote refused - no verified rule for this product",
                call_id=call_id,
                product=product_title,
                quote_rule=specs.quote_rule,
                length_mm=specs.length_mm,
                width_mm=specs.width_mm,
                coverage_m2_per_board=specs.coverage_m2_per_board,
                boards_per_pallet=specs.boards_per_pallet,
                price_unit=specs.price_unit,
            )
            # Deterministic, not left to the model to remember - same
            # reasoning as get_order_status/get_product_price above.
            # SYSTEM_PROMPT no longer tells the model to call
            # log_callback_request for this outcome itself - doing both
            # would double-log.
            _log_follow_up(
                callback_store,
                callback_policy,
                "dead_end",
                call_id=call_id,
                reason=f"no verified coverage rule for product: {product_title}",
                order_number=None,
            )
            return json.dumps(
                {
                    "quote_available": False,
                    "product": product_title,
                    "reason": quantity.coverage_note,
                }
            )

        # Persisted the same way, and for the same reason, as
        # _get_order_status' record_order_lookup_sync: a quote call has no
        # order number, so without this the portal's Calls page can only
        # label it "Unknown order". Deliberately only on the verified path -
        # an unverified result gave the caller no quote at all, and already
        # logs its own callback above.
        session_store.record_quote_sync(call_id=call_id)

        # What the listed price actually buys. The 4.8m board is listed at
        # £2,930 for a 98-board pallet, and multiplying that per board
        # produced a £102,550 quote for 25m² - so the unit is read from the
        # product's own price_unit metafield rather than assumed to be one
        # board. An unset price_unit means per-unit pricing, which is every
        # product in the catalogue except that one.
        sold_by_pallet = (specs.price_unit or "board").lower() == "pallet"
        units = quantity.pallets if sold_by_pallet else quantity.boards
        unit_name = "pallet" if sold_by_pallet else quantity.unit

        variant_price = variant.price_gbp if variant is not None else product.price_gbp
        unit_price_gbp = None
        total_price_gbp = None
        if variant_price is not None and units is not None:
            unit_price_gbp = float(variant_price)
            total_price_gbp = round(unit_price_gbp * units, 2)
            # Makes every fully-successful quote trackable/chaseable/
            # assignable on the portal's Cases page by default, same
            # "deterministic, not left to the model" reasoning as the
            # not_found logs elsewhere in this file. Deliberately only on
            # THIS branch: the price-unavailable branch below logs its own
            # distinct-reason row, so every quote outcome ends up with
            # exactly one row either way.
            _log_follow_up(
                callback_store,
                callback_policy,
                "quote",
                call_id=call_id,
                reason="quote follow-up",
                order_number=None,
            )
        else:
            # Quantity is known but price isn't - never silently give a
            # quote with no price (THE GOLDEN RULE). A pallet-priced
            # product whose rule didn't produce a pallet count lands here
            # too, rather than being priced per board.
            _log_follow_up(
                callback_store,
                callback_policy,
                "dead_end",
                call_id=call_id,
                reason=f"decking quote price unavailable for: {product_title}",
                order_number=None,
            )

        # Working through the accessories the board needs (the brief,
        # section 7), starting with edges: only the trims this board's own
        # data names, and only once a board quote has landed. Carried on the
        # tool result because the system prompt is at its size budget - and
        # the colour step showed the model follows a tool's next step.
        next_step = None
        if quantity.measure == "area" and specs.edge_trims:
            next_step = (
                "End this reply by asking whether any edges of the deck are exposed and need "
                "finishing, instead of asking about the basket - the basket card shows either "
                "way. Offer each of edge_trim_options as an <option>, plus <option>No trims "
                "needed</option>. One finish per edge - never both on the same edge. If they "
                "pick one, call get_product_price with its name to show its colours (suggest "
                "the one matching this board if it is listed), then ask how many metres of "
                "exposed edge, then call get_decking_quote with lineal_m; it joins the same "
                "estimate."
            )
        elif specs.end_post:
            # master_kb.txt bal_end_post: "an end post is required to complete
            # a balustrade run. The End Post Kit is separate."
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
                "variant": variant.title if variant is not None else None,
                "variant_id": variant.variant_id if variant is not None else product.variant_id,
                "sku": variant.sku if variant is not None else None,
                "order_code": variant.order_code if variant is not None else None,
                # TradePrice prices by (numeric Shopify product id, SKU) -
                # confirmed on the live storefront: getPricingForVariant(
                # "15788948160852", "DB-36-BLK") returned the B2B price list's
                # £14.99. The gid prefix is Shopify's, not TradePrice's.
                "product_id": (product.product_id or "").rsplit("/", 1)[-1] or None,
                # Carried to the storefront card as links, never through the
                # model's own text - a URL it copied could be corrupted the
                # way its tool arguments are.
                "product_handle": product.product_handle,
                "installation_guide_url": specs.installation_guide_url,
                "area_m2": quantity.area_m2,
                "lineal_m": quantity.lineal_m,
                "width_m": quantity.width_m,
                "height_m": quantity.height_m,
                "runs": quantity.runs,
                # The count in whatever unit this product is quoted in -
                # boards, pallets or trims. "boards" is kept for the area
                # rules the prompt and older callers already read.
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

    def _search_knowledge_base(input_: dict[str, Any], call_id: str) -> str:
        return knowledge_base_search.search(input_["query"])

    def _get_product_price(input_: dict[str, Any], call_id: str) -> str:
        product_name = input_["product_name"]
        # Exceptions (e.g. ShopifyGraphQLError - a scope/network/API
        # failure) are caught here, not left to propagate to llm.py's
        # generic tool-error handling, specifically so a callback still
        # gets logged deterministically on a genuine failure, not just a
        # clean not-found - same "guaranteed, not left to the model"
        # reasoning as _get_order_status above. Caught as a plain
        # Exception, not a Shopify-specific type - ProductPriceLookup is
        # meant to stay swappable to a different backend later, and this
        # module shouldn't know about Shopify's own exception types.
        try:
            result = product_price_lookup.get_product_price(product_name)
        except Exception as exc:  # noqa: BLE001 - reported to the model, not swallowed
            _log_follow_up(
                callback_store,
                callback_policy,
                "dead_end",
                call_id=call_id,
                reason=f"product price lookup failed: {product_name}",
                order_number=None,
            )
            return json.dumps({"found": False, "error": f"lookup failed: {exc}"})

        if not result.found:
            # Deterministic, not left to the model to remember - see
            # _get_order_status above for the full reasoning. SYSTEM_PROMPT
            # (main.py) no longer tells the model to call
            # log_callback_request for this outcome itself - doing both
            # would double-log.
            _log_follow_up(
                callback_store,
                callback_policy,
                "recoverable",
                call_id=call_id,
                reason=f"product not found: {product_name}",
                order_number=None,
            )
        # Told here rather than only in the system prompt, because the
        # prompt has now failed twice at it: two separate real sessions
        # opened with "Is this the one you're after? And what area are you
        # looking to cover?", asking for the area before the customer had
        # confirmed anything. A tool result is where this model reliably
        # takes instruction - the same move fixed the colour step.
        next_step = None
        ranges = bool(result.product_options) and all(
            option.kind == "range" for option in result.product_options or []
        )
        if result.found:
            if ranges:
                next_step = (
                    "These are product ranges, each sold in several colours. Ask which range "
                    "they want. When they pick one, call get_product_price again with that "
                    "range's name to list its colours. Do not ask for the area yet."
                )
            elif result.product_options:
                next_step = (
                    "Ask the customer to confirm which of these products they want. Do not "
                    "ask for the area in this message."
                )
            else:
                next_step = (
                    "Confirm this is the product they want. Do not ask for the area in the "
                    "same message - ask for it only after they have confirmed the product."
                )

        return json.dumps(
            {
                "found": result.found,
                "next_step": next_step,
                # The id is what get_decking_quote takes. Returned for the
                # single-match case too, so a quote never has to be
                # re-resolved from a title.
                "product_id": result.product_id,
                "product_title": result.product_title,
                "price_gbp": result.price_gbp,
                "in_stock": result.in_stock,
                "product_options": (
                    [
                        {
                            "product_id": option.product_id,
                            "title": option.title,
                            # Copy into <option>...</option> exactly. The
                            # storefront sends back only what precedes
                            # " · " and shows the rest under the button.
                            "choice": option.choice or option.title,
                            "kind": option.kind,
                        }
                        for option in result.product_options
                    ]
                    if result.product_options
                    else None
                ),
            }
        )

    return [
        ToolSpec(
            name="get_decking_quote",
            description=(
                "Calculate how many boards, pallets, trims, balustrade kits or wall panels are "
                "needed and their live total price, using Greenleaf Gardens' exact business rules "
                "(never estimate this yourself). Takes the EXACT product title the customer "
                "chose from get_product_price, plus the measurement that product needs: "
                "area_m2 for boards, lineal_m for trims and balustrade runs, runs for end "
                "posts, width_m and height_m for wall panels - if the wrong one is given it "
                "says which it needs. Returns quote_available=false "
                "with a reason for any product Greenleaf Gardens has no verified rule for (wide "
                "boards, step boards, fixings), rather than guessing. When a quote is "
                "available, quantity and unit give the count, and price_available says "
                "whether a live price could also be confirmed."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": (
                            "The exact product title the customer picked, copied character "
                            "for character from get_product_price's result (e.g. '3.6m "
                            "Woodgrain Composite Decking Board - Anthracite'). A title that "
                            "is not in the catalogue exactly as written is refused rather "
                            "than matched to something similar."
                        ),
                    },
                    "area_m2": {
                        "type": "number",
                        "description": "Area to cover, in square metres - for boards",
                    },
                    "lineal_m": {
                        "type": "number",
                        "description": (
                            "Length in metres - of edge to finish for a trim (one trim type "
                            "per call), or of the run for balustrade kits."
                        ),
                    },
                    "runs": {
                        "type": "integer",
                        "description": (
                            "How many separate straight balustrade runs - for end post kits."
                        ),
                    },
                    "width_m": {
                        "type": "number",
                        "description": "Wall width in metres - for living or flower wall panels",
                    },
                    "height_m": {
                        "type": "number",
                        "description": "Wall height in metres - for living or flower wall panels",
                    },
                    "variant": {
                        "type": "string",
                        "description": (
                            "The colour the customer chose, copied exactly from the "
                            "variant_options this tool returns (e.g. 'Anthracite'). Required "
                            "for any product sold in more than one colour; the tool says so "
                            "and lists them rather than guessing."
                        ),
                    },
                },
                "required": ["product"],
            },
            execute=_get_decking_quote,
        ),
        ToolSpec(
            name="search_knowledge_base",
            description=(
                "Search Greenleaf Gardens' product catalogue, policies, and FAQ records for "
                "product details, materials, delivery, returns, warranties, and general "
                "policy questions. Never use this for order status or exact current "
                "price/stock - say those can't be confirmed from stored data."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The caller's question, in their own words or close to it",
                    }
                },
                "required": ["query"],
            },
            execute=_search_knowledge_base,
        ),
        ToolSpec(
            name="get_product_price",
            description=(
                "Look up the current live price and stock status for a specific product by "
                "name. If the name is broad, returns product_options so the customer can "
                "choose one; quote against the exact title they pick. Always use this for "
                "price/stock questions - never state a price or "
                "stock level from search_knowledge_base or anywhere else, prices change "
                "constantly and only this tool reflects the current live value. Returns "
                "found=false if the product can't be matched."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": (
                            "The product line, using compact board-size notation - e.g. "
                            "'standard 3.6m board', '4.8m board', 'PremiumBoard Enhanced Grain'. "
                            "Never spell out units ('3.6 metres') - the live catalogue's titles "
                            "use the compact form and a spelled-out search will not match. Never "
                            "include a colour or finish name (e.g. 'anthracite', 'black') - this "
                            "only matches the general product line, colour isn't searchable yet."
                        ),
                    }
                },
                "required": ["product_name"],
            },
            execute=_get_product_price,
        ),
    ]


def _iso(epoch_seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch_seconds))
