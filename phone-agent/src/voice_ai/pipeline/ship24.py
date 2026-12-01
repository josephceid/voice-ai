"""Ship24 tracking client, and the real TrackingLookup implementation
(pipeline/tools.py's TrackingLookup ABC) backing get_tracking_details -
gives the assistant live courier tracking (status, latest location, and
estimated delivery date) for an order's tracking_number, once
ShopifyOrderLookup has returned one from get_order_status.

Confirmed directly against Ship24's own OpenAPI spec
(docs.ship24.com/assets/openapi/ship24-tracking-api.yaml) before building
this, not assumed from memory:

    POST https://api.ship24.com/public/v1/trackers/track
    Authorization: Bearer <api_key>
    Content-Type: application/json
    Body: {"trackingNumber": "..."}

This single endpoint creates a Tracker for the tracking number (if one
doesn't already exist) AND returns tracking results in the same call - no
separate "register, then poll" step needed. Response shape:

    {"data": {"trackings": [{"shipment": {...}, "events": [...]}]}}

- `shipment.statusMilestone` is one of (per Ship24's own status docs,
  https://docs.ship24.com/status/): pending, info_received, in_transit,
  out_for_delivery, failed_attempt, available_for_pickup, delivered,
  exception. "pending" specifically means "the shipment doesn't have
  events available yet, or can't be found" - Ship24's documented value
  for "not found"; there's no separate 404 case for an unrecognized
  tracking number, `data.trackings` is simply empty instead if Ship24
  has genuinely never seen the number at all.
- `events` is sorted latest-first (confirmed from the spec's own example
  payload - descending `order` values), so events[0] is the most recent
  update.
- `shipment.delivery.estimatedDeliveryDate` is the estimated delivery
  date, when the courier provides one - absent (not just null) otherwise.

Deliberately NOT passed a `courierCode` (e.g. for Royal Mail), even though
ShopifyOrderLookup gives us a carrier name string. Ship24's own docs say
courierCode is optional ("recommended to improve tracking accuracy", not
required), and mapping a free-text carrier name like "Royal Mail" to
Ship24's own courier code taxonomy would need a separate
`/public/v1/couriers` lookup and a fuzzy-matching step that's neither
confirmed nor necessary - Ship24 auto-detects the courier from the
tracking number's own format when the field is omitted.

Real, documented latency risk, not yet measured against a real call:
Ship24's docs say the very FIRST lookup for a brand-new tracking number
can take "a few seconds, up to 1 minute" while it queries the courier
live - subsequent calls for the same number are instant, since the
Tracker already exists. A one-minute silent gap mid-call would be a
severe caller-experience regression, so this uses a
_REQUEST_TIMEOUT_SECONDS well under that documented worst case rather
than waiting it out - a genuinely cold tracking number may come back as
"not found" here even though Ship24 would have produced real data given
longer. SYSTEM_PROMPT (main.py) has the assistant say it's checking
before calling this tool, so a caller isn't met with dead air either way.
"""

import json
import logging
import urllib.error
import urllib.request
from typing import Any

from voice_ai.logging_utils import log_with_fields
from voice_ai.pipeline.tools import TrackingDetailsResult, TrackingLookup

logger = logging.getLogger(__name__)

_TRACK_URL = "https://api.ship24.com/public/v1/trackers/track"

# See module docstring - bounds how long a live call can go silent for
# during a get_tracking_details tool call, rather than waiting out
# Ship24's documented up-to-a-minute worst case for a brand-new tracking
# number.
_REQUEST_TIMEOUT_SECONDS = 10.0

# Ship24's own documented statusMilestone value meaning "no events yet, or
# this tracking number can't be found" - see module docstring.
_PENDING_STATUS_MILESTONE = "pending"


class Ship24TrackingLookup(TrackingLookup):
    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    def get_tracking_details(self, tracking_number: str) -> TrackingDetailsResult:
        request = urllib.request.Request(
            _TRACK_URL,
            data=json.dumps({"trackingNumber": tracking_number}).encode(),
            method="POST",
        )
        request.add_header("Authorization", f"Bearer {self._api_key}")
        request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(  # noqa: S310 - fixed Ship24 host, not user input
                request, timeout=_REQUEST_TIMEOUT_SECONDS
            ) as response:
                body = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            # Real incident (chat/prompt.py's Edit 6): Ship24 rejects a
            # malformed/corrupted tracking_number with a real 400, and its
            # response body is a JSON object explaining exactly why
            # ({"errors": [{"code": ..., "message": ...}]}) - confirmed
            # directly against the live API. The bare exception's own
            # str() is only the status line ("HTTP Error 400: Bad
            # Request"), which is what made the actual cause take a live
            # reproduction to diagnose the first time. Logged and
            # re-raised, not swallowed - the caller (pipeline/tools.py's
            # _get_tracking_details) still owns deciding what the model
            # sees.
            error_body = exc.read().decode(errors="replace")
            log_with_fields(
                logger,
                logging.WARNING,
                "Ship24 rejected the request",
                tracking_number=tracking_number,
                status_code=exc.code,
                response_body=error_body,
            )
            raise

        trackings = body["data"]["trackings"]
        if not trackings:
            log_with_fields(
                logger,
                logging.INFO,
                "Ship24 has no tracker at all for this tracking number",
                tracking_number=tracking_number,
            )
            return TrackingDetailsResult(found=False)

        tracking: dict[str, Any] = trackings[0]
        shipment: dict[str, Any] = tracking.get("shipment") or {}
        status_milestone = shipment.get("statusMilestone")
        if status_milestone == _PENDING_STATUS_MILESTONE:
            # Previously unlogged - the sibling "no tracker at all" branch
            # above already had this, but this one didn't, which is what
            # made the real incident this module docstring warned about
            # ("not yet measured against a real call") take a manual
            # Shopify+Ship24 replay to diagnose instead of a log line. See
            # tools.py's _get_order_status for the fix that addresses the
            # actual cause (a cold tracker, not a code bug).
            log_with_fields(
                logger,
                logging.INFO,
                "Ship24 tracker exists but has no resolved status yet (pending)",
                tracking_number=tracking_number,
            )
            return TrackingDetailsResult(found=False)

        events: list[dict[str, Any]] = tracking.get("events") or []
        latest_event = events[0] if events else {}
        delivery: dict[str, Any] = shipment.get("delivery") or {}
        # Real response inspected directly against a live tracking number
        # (order 1002, Evri H05WYA0003058377) while investigating a
        # separate incident (chat/prompt.py's Edit 6) - Ship24 carries TWO
        # distinct delivery-date fields, its own algorithmic estimate
        # (estimatedDeliveryDate) and the courier's own stated one
        # (courierEstimatedDeliveryDate); only the former was ever read
        # here, so a shipment where Ship24 has no estimate of its own but
        # the courier gave one anyway silently reported no date at all.
        # Falls back to the courier's figure rather than exposing a second
        # field - both are equally legitimate estimates, and the prompt
        # only ever needs one value it's allowed to state.
        estimated_delivery_date = delivery.get("estimatedDeliveryDate") or delivery.get(
            "courierEstimatedDeliveryDate"
        )
        # Real incident, found directly from a live customer report (two
        # real orders, both already delivered, both given a wrong or
        # missing delivery date): once status_milestone is "delivered",
        # BOTH date fields above are routinely null - confirmed against
        # two real live trackers, not hypothetical - because they are
        # forward-looking ESTIMATES that Ship24/the courier stop
        # populating once the parcel has actually arrived. Nothing in this
        # function previously read the shipment's *actual* delivery
        # timestamp at all, so the model had no correct date to state:
        # one live reply just said "already been delivered" with no date,
        # and a second fabricated one by reusing the shipment's *dispatch*
        # date from get_order_status's own earlier result still in
        # context, misreporting the real delivery date by a day. The real
        # value lives in a third, separate place - `statistics.timestamps
        # .deliveredDatetime` (confirmed directly against both live
        # trackers) - falling back to the latest event's own
        # occurrenceDatetime when that top-level statistic is ever
        # missing but the latest event's own status already says
        # "Delivered" (defensive; not observed missing on either real
        # tracker checked).
        delivered_date: str | None = None
        if status_milestone == "delivered":
            statistics: dict[str, Any] = tracking.get("statistics") or {}
            timestamps: dict[str, Any] = statistics.get("timestamps") or {}
            delivered_date = timestamps.get("deliveredDatetime") or latest_event.get(
                "occurrenceDatetime"
            )
        return TrackingDetailsResult(
            found=True,
            status_milestone=status_milestone,
            latest_update=latest_event.get("status"),
            location=latest_event.get("location"),
            estimated_delivery_date=estimated_delivery_date,
            delivered_date=delivered_date,
        )
