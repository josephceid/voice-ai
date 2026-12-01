import io
import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from voice_ai.pipeline.ship24 import Ship24TrackingLookup


def _track_response(body: dict) -> io.BytesIO:
    return io.BytesIO(json.dumps(body).encode())


def _tracking_payload(
    status_milestone: str,
    events: list[dict] | None = None,
    estimated_delivery_date: str | None = None,
    courier_estimated_delivery_date: str | None = None,
    delivered_datetime: str | None = None,
) -> dict:
    tracking: dict = {
        "shipment": {
            "statusMilestone": status_milestone,
            "delivery": {
                "estimatedDeliveryDate": estimated_delivery_date,
                "courierEstimatedDeliveryDate": courier_estimated_delivery_date,
            },
        },
        "events": events or [],
    }
    if delivered_datetime is not None:
        tracking["statistics"] = {"timestamps": {"deliveredDatetime": delivered_datetime}}
    return {"data": {"trackings": [tracking]}}


def test_get_tracking_details_sends_the_tracking_number_with_bearer_auth() -> None:
    fake_urlopen = MagicMock(return_value=_track_response(_tracking_payload("in_transit")))

    with patch("urllib.request.urlopen", fake_urlopen):
        Ship24TrackingLookup(api_key="test-key").get_tracking_details("VU000000000GB")

    request = fake_urlopen.call_args.args[0]
    assert request.full_url == "https://api.ship24.com/public/v1/trackers/track"
    assert request.get_header("Authorization") == "Bearer test-key"
    assert json.loads(request.data) == {"trackingNumber": "VU000000000GB"}
    # Deliberately no courierCode - see the module docstring for why this
    # is left to Ship24's own auto-detection rather than mapped from a
    # free-text carrier name.
    assert "courierCode" not in json.loads(request.data)


def test_get_tracking_details_maps_the_latest_event_and_delivery_estimate() -> None:
    fake_urlopen = MagicMock(
        return_value=_track_response(
            _tracking_payload(
                "in_transit",
                events=[
                    {"status": "Departed regional facility", "location": "LONDON, UK"},
                    {"status": "Accepted by carrier", "location": "MANCHESTER, UK"},
                ],
                estimated_delivery_date="2026-09-06T18:00:00",
            )
        )
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        result = Ship24TrackingLookup(api_key="test-key").get_tracking_details("VU000000000GB")

    assert result.found is True
    assert result.status_milestone == "in_transit"
    # events[0], not the last one - Ship24's own example payload confirms
    # the array is sorted latest-first (descending `order` values).
    assert result.latest_update == "Departed regional facility"
    assert result.location == "LONDON, UK"
    assert result.estimated_delivery_date == "2026-09-06T18:00:00"


def test_get_tracking_details_falls_back_to_the_couriers_own_delivery_estimate() -> None:
    # Real response shape inspected directly against a live tracking
    # number (order 1002, Evri) while investigating a separate incident -
    # Ship24 carries two distinct delivery-date fields; when its own
    # algorithmic estimate is absent but the courier gave one anyway, that
    # should still surface rather than reporting no date at all.
    fake_urlopen = MagicMock(
        return_value=_track_response(
            _tracking_payload(
                "in_transit",
                estimated_delivery_date=None,
                courier_estimated_delivery_date="2026-09-07T12:00:00",
            )
        )
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        result = Ship24TrackingLookup(api_key="test-key").get_tracking_details("VU000000000GB")

    assert result.estimated_delivery_date == "2026-09-07T12:00:00"


def test_get_tracking_details_prefers_ship24s_own_estimate_over_the_couriers() -> None:
    fake_urlopen = MagicMock(
        return_value=_track_response(
            _tracking_payload(
                "in_transit",
                estimated_delivery_date="2026-09-06T18:00:00",
                courier_estimated_delivery_date="2026-09-07T12:00:00",
            )
        )
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        result = Ship24TrackingLookup(api_key="test-key").get_tracking_details("VU000000000GB")

    assert result.estimated_delivery_date == "2026-09-06T18:00:00"


def test_get_tracking_details_reraises_http_errors_after_logging_the_real_body() -> None:
    # Real incident (chat/prompt.py's Edit 6): Ship24 rejects a
    # malformed/corrupted tracking_number with a real 400, and its
    # response body is a JSON object explaining exactly why - confirmed
    # directly against the live API. This must still propagate to the
    # caller (pipeline/tools.py owns deciding what the model sees), the
    # point of catching it here at all is only to log the real body
    # before it's lost.
    error_body = b'{"errors":[{"code":"validation_error","message":"invalid trackingNumber"}]}'
    http_error = urllib.error.HTTPError(
        "https://api.ship24.com/public/v1/trackers/track",
        400,
        "Bad Request",
        {},  # type: ignore[arg-type]
        io.BytesIO(error_body),
    )
    fake_urlopen = MagicMock(side_effect=http_error)

    with (
        patch("urllib.request.urlopen", fake_urlopen),
        pytest.raises(urllib.error.HTTPError),
    ):
        Ship24TrackingLookup(api_key="test-key").get_tracking_details("1002")


def test_get_tracking_details_reports_not_found_for_an_empty_trackings_array() -> None:
    # Ship24 has never seen this tracking number at all - not a 404, just
    # an empty array in an otherwise-200 response.
    fake_urlopen = MagicMock(return_value=_track_response({"data": {"trackings": []}}))

    with patch("urllib.request.urlopen", fake_urlopen):
        result = Ship24TrackingLookup(api_key="test-key").get_tracking_details("unknown-number")

    assert result.found is False


def test_get_tracking_details_reports_the_real_delivered_date_once_delivered() -> None:
    # Real incident, confirmed against two live trackers (orders 1002 and
    # 1003) - once statusMilestone is "delivered", estimatedDeliveryDate/
    # courierEstimatedDeliveryDate both go null (they're forward-looking
    # estimates, not facts about what already happened), so the real date
    # has to come from statistics.timestamps.deliveredDatetime instead -
    # a field nothing read before this fix.
    fake_urlopen = MagicMock(
        return_value=_track_response(
            _tracking_payload(
                "delivered",
                events=[{"status": "Delivered", "occurrenceDatetime": "2026-09-07T09:30:26Z"}],
                estimated_delivery_date=None,
                courier_estimated_delivery_date=None,
                delivered_datetime="2026-09-07T09:30:26Z",
            )
        )
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        result = Ship24TrackingLookup(api_key="test-key").get_tracking_details("VU000000000GB")

    assert result.status_milestone == "delivered"
    assert result.delivered_date == "2026-09-07T09:30:26Z"
    assert result.estimated_delivery_date is None


def test_get_tracking_details_falls_back_to_the_latest_events_own_datetime() -> None:
    # Defensive fallback for if statistics.timestamps is ever missing
    # despite the latest event already saying "Delivered" - not observed
    # on either real tracker checked, but the latest event's own
    # occurrenceDatetime means the same thing when it happens.
    fake_urlopen = MagicMock(
        return_value=_track_response(
            _tracking_payload(
                "delivered",
                events=[{"status": "Delivered", "occurrenceDatetime": "2026-09-09T15:35:44Z"}],
            )
        )
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        result = Ship24TrackingLookup(api_key="test-key").get_tracking_details("VU000000000GB")

    assert result.delivered_date == "2026-09-09T15:35:44Z"


def test_get_tracking_details_never_reports_a_delivered_date_before_delivery() -> None:
    fake_urlopen = MagicMock(
        return_value=_track_response(
            _tracking_payload(
                "in_transit",
                events=[{"status": "In Transit", "occurrenceDatetime": "2026-09-06T10:00:00Z"}],
            )
        )
    )

    with patch("urllib.request.urlopen", fake_urlopen):
        result = Ship24TrackingLookup(api_key="test-key").get_tracking_details("VU000000000GB")

    assert result.delivered_date is None


def test_get_tracking_details_reports_not_found_for_pending_status_milestone() -> None:
    # Ship24's own documented meaning of statusMilestone == "pending": "the
    # shipment doesn't have events available yet or can't be found" - the
    # tracker was created but has no real data, which should read the same
    # as not-found to the caller, not as a real (empty) tracking state.
    fake_urlopen = MagicMock(return_value=_track_response(_tracking_payload("pending")))

    with patch("urllib.request.urlopen", fake_urlopen):
        result = Ship24TrackingLookup(api_key="test-key").get_tracking_details("VU000000000GB")

    assert result.found is False
