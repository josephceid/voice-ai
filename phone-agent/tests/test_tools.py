import json
import logging
import threading
import time
from datetime import date
from unittest.mock import MagicMock, patch

import pytest

from voice_ai.pipeline.material_calculator import ProductSpecs
from voice_ai.pipeline.tool_spec import ToolSpec
from voice_ai.pipeline.tools import (
    CallbackPolicy,
    CallbackStore,
    LoggingTrackingEmailSender,
    MockOrderLookup,
    MockProductPriceLookup,
    MockTrackingLookup,
    OrderStatusResult,
    ProductOption,
    ProductPriceLookup,
    ProductPriceResult,
    ProductVariant,
    TrackingDetailsResult,
    _spoken_date,
    _spoken_datetime,
    build_knowledge_tools,
    build_order_status_tools,
)


def test_spoken_date_drops_the_year_when_it_is_the_current_one() -> None:
    # Real call: the ISO string was read out as "two zero two six September
    # eighth", and rewriting it as "8 September 2026" still produced "two
    # zero two six" for the year - so a current-year date carries no year.
    today = date(2026, 9, 8)
    assert _spoken_date("2026-09-08", today=today) == "8 September"
    assert _spoken_date("2026-08-28", today=today) == "28 August"


def test_spoken_date_keeps_the_year_on_an_older_date() -> None:
    # Read digit by digit, which is accepted: "shipped in 2024" is worth
    # saying awkwardly rather than being dropped and sounding like this year.
    assert _spoken_date("2024-08-28", today=date(2026, 9, 8)) == "28 August 2024"


def test_spoken_date_passes_through_anything_that_is_not_an_iso_date() -> None:
    # Degrades to the old behaviour rather than raising mid-call.
    assert _spoken_date(None) is None
    assert _spoken_date("") == ""
    assert _spoken_date("28/08/2026") == "28/08/2026"


def test_spoken_datetime_drops_the_year_and_the_time_of_day() -> None:
    # Real Ship24 value, not a hypothetical - see _spoken_datetime's own
    # docstring for the incident this fixes. Time-of-day is dropped
    # deliberately, matching _spoken_date's own bare-date precedent -
    # a customer cares which day, not the exact minute.
    today = date(2026, 9, 8)
    assert _spoken_datetime("2026-09-07T09:30:26Z", today=today) == "7 September"


def test_spoken_datetime_keeps_the_year_on_an_older_date() -> None:
    assert _spoken_datetime("2024-08-28T10:00:00Z", today=date(2026, 9, 8)) == "28 August 2024"


def test_spoken_datetime_tolerates_fractional_seconds() -> None:
    # Real-world format variance a third-party API is free to introduce
    # without notice - confirmed datetime.fromisoformat handles this
    # directly rather than a fixed strptime format string.
    today = date(2026, 9, 8)
    assert _spoken_datetime("2026-09-07T09:30:26.123Z", today=today) == "7 September"


def test_spoken_datetime_passes_through_anything_unparseable() -> None:
    assert _spoken_datetime(None) is None
    assert _spoken_datetime("") == ""
    assert _spoken_datetime("not a date") == "not a date"


def test_get_order_status_returns_the_shipped_date_in_spoken_form() -> None:
    order_lookup = MagicMock()
    order_lookup.get_order_status.return_value = OrderStatusResult(
        status="shipped", carrier="Royal Mail", shipped_date="2026-09-08"
    )
    tools = build_order_status_tools(
        order_lookup=order_lookup,
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=MockTrackingLookup(),
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    result = tool.execute({"order_number": "1002"}, "call-123")

    assert '"shipped_date": "8 September' in result
    assert "2026-09-08" not in result


def test_mock_order_lookup_returns_shipped_for_a_known_order() -> None:
    result = MockOrderLookup().get_order_status("12345")

    assert result == OrderStatusResult(
        status="shipped", carrier="Royal Mail", shipped_date="2026-08-28"
    )


def test_mock_order_lookup_returns_processing_for_a_known_order() -> None:
    result = MockOrderLookup().get_order_status("67890")

    assert result.status == "processing"


def test_mock_order_lookup_returns_not_found_for_an_unknown_order() -> None:
    result = MockOrderLookup().get_order_status("00000")

    assert result.status == "not_found"


def test_mock_order_lookup_normalizes_formatting_variance() -> None:
    # STT/model output may not come back as a clean digit string.
    assert MockOrderLookup().get_order_status("1 2 3 4 5").status == "shipped"
    assert MockOrderLookup().get_order_status("order 12345").status == "shipped"


def test_logging_tracking_email_sender_does_not_raise() -> None:
    LoggingTrackingEmailSender().send_tracking_email("12345", call_id="call-123")


def _store_with_fake_table() -> tuple[CallbackStore, MagicMock]:
    fake_table = MagicMock()
    fake_resource = MagicMock()
    fake_resource.Table.return_value = fake_table

    with patch("boto3.resource", return_value=fake_resource):
        store = CallbackStore(table_name="voice-ai-callback-requests-dev", region="eu-west-2")

    return store, fake_table


def test_callback_store_logs_the_reason_and_order_number() -> None:
    store, fake_table = _store_with_fake_table()

    store.log_callback_request(call_id="call-123", reason="order not found", order_number="99999")

    item = fake_table.put_item.call_args.kwargs["Item"]
    assert item["call_id"] == "call-123"
    assert item["reason"] == "order not found"
    assert item["order_number"] == "99999"
    assert item["status"] == "pending"


def test_callback_store_defaults_order_number_to_empty_string() -> None:
    store, fake_table = _store_with_fake_table()

    store.log_callback_request(
        call_id="call-123", reason="caller requested a human", order_number=None
    )

    assert fake_table.put_item.call_args.kwargs["Item"]["order_number"] == ""


def test_callback_store_writes_the_email_when_given() -> None:
    store, fake_table = _store_with_fake_table()

    store.log_callback_request(
        call_id="call-123",
        reason="caller requested a human",
        order_number=None,
        email="customer@example.com",
    )

    assert fake_table.put_item.call_args.kwargs["Item"]["email"] == "customer@example.com"


def test_callback_store_omits_the_email_attribute_when_not_given() -> None:
    # Absence must mean "no email" - not stored as "" the way order_number
    # defaults, since the portal reads this field as optional and "" would
    # read as "asked and got nothing" rather than "never asked at all."
    store, fake_table = _store_with_fake_table()

    store.log_callback_request(call_id="call-123", reason="order not found", order_number="99999")

    assert "email" not in fake_table.put_item.call_args.kwargs["Item"]


def test_callback_store_gives_two_requests_distinct_request_ids() -> None:
    store, fake_table = _store_with_fake_table()

    store.log_callback_request(call_id="call-123", reason="a", order_number=None)
    store.log_callback_request(call_id="call-123", reason="b", order_number=None)

    first_id = fake_table.put_item.call_args_list[0].kwargs["Item"]["request_id"]
    second_id = fake_table.put_item.call_args_list[1].kwargs["Item"]["request_id"]
    assert first_id != second_id


def test_build_order_status_tools_wires_get_order_status_to_the_lookup() -> None:
    order_lookup = MockOrderLookup()
    tools = build_order_status_tools(
        order_lookup=order_lookup,
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=MockTrackingLookup(),
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    result = tool.execute({"order_number": "12345"}, "call-123")

    assert '"status": "shipped"' in result


def test_get_order_status_reports_a_lookup_failure_without_raising_or_logging_a_callback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Real incident: an unhandled exception here (a genuine Shopify outage -
    # the custom app had been uninstalled from the store) propagated to
    # llm.py's generic tool-error handler, which logs no exception detail at
    # all - the real cause was only found by reproducing the call locally.
    # Distinct from not_found (same reasoning as get_tracking_details): the
    # caller's order might be fine, the lookup itself just broke, so this
    # deliberately does NOT log a callback here - SYSTEM_PROMPT's own "IF
    # THE LOOKUP FAILS OR TIMES OUT" section calls log_callback_request
    # itself, once, rather than trusting the model AND this tool to both do
    # it (which would double-log, the same reasoning as the not_found path).
    caplog.set_level(logging.WARNING)
    order_lookup = MagicMock()
    order_lookup.get_order_status.side_effect = RuntimeError("Oauth error app_not_installed")
    callback_store = MagicMock()
    tools = build_order_status_tools(
        order_lookup=order_lookup,
        email_sender=LoggingTrackingEmailSender(),
        callback_store=callback_store,
        call_terminator=MagicMock(),
        tracking_lookup=MockTrackingLookup(),
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    result = tool.execute({"order_number": "12345"}, "call-123")

    assert '"status": "lookup_failed"' in result
    assert "app_not_installed" in result
    callback_store.log_callback_request.assert_not_called()
    assert any(r.message == "Order status lookup failed" for r in caplog.records)


def test_get_order_status_does_not_persist_a_session_outcome_on_lookup_failure() -> None:
    order_lookup = MagicMock()
    order_lookup.get_order_status.side_effect = RuntimeError("boom")
    session_store = MagicMock()
    tools = build_order_status_tools(
        order_lookup=order_lookup,
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=MockTrackingLookup(),
        session_store=session_store,
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    tool.execute({"order_number": "12345"}, "call-123")

    session_store.record_order_lookup_sync.assert_not_called()


def test_get_order_status_logs_a_callback_automatically_on_not_found() -> None:
    # Regression/reliability check: this must not depend on the model
    # separately deciding to call log_callback_request - see
    # _get_order_status's comment in pipeline/tools.py.
    callback_store = MagicMock()
    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),
        email_sender=LoggingTrackingEmailSender(),
        callback_store=callback_store,
        call_terminator=MagicMock(),
        tracking_lookup=MockTrackingLookup(),
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    tool.execute({"order_number": "00000"}, "call-123")

    callback_store.log_callback_request.assert_called_once_with(
        call_id="call-123", reason="order not found", order_number="00000"
    )


def test_get_order_status_persists_the_outcome_to_the_session() -> None:
    # The customer portal (web/) reads order_number/outcome off the session
    # row - this must happen for every outcome, not just not_found.
    session_store = MagicMock()
    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=MockTrackingLookup(),
        session_store=session_store,
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    tool.execute({"order_number": "12345"}, "call-123")

    session_store.record_order_lookup_sync.assert_called_once_with(
        call_id="call-123", order_number="12345", outcome="shipped"
    )


def test_get_order_status_does_not_log_a_callback_when_the_order_is_found() -> None:
    callback_store = MagicMock()
    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),
        email_sender=LoggingTrackingEmailSender(),
        callback_store=callback_store,
        call_terminator=MagicMock(),
        tracking_lookup=MockTrackingLookup(),
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    tool.execute({"order_number": "12345"}, "call-123")

    callback_store.log_callback_request.assert_not_called()


def test_build_order_status_tools_wires_log_callback_request_to_the_store() -> None:
    callback_store = MagicMock()
    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),
        email_sender=LoggingTrackingEmailSender(),
        callback_store=callback_store,
        call_terminator=MagicMock(),
        tracking_lookup=MockTrackingLookup(),
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "log_callback_request")

    tool.execute({"reason": "order not found"}, "call-123")

    callback_store.log_callback_request.assert_called_once_with(
        call_id="call-123", reason="order not found", order_number=None, email=None
    )


def test_build_order_status_tools_wires_end_call_to_the_terminator() -> None:
    call_terminator = MagicMock()
    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=call_terminator,
        tracking_lookup=MockTrackingLookup(),
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "end_call")

    tool.execute({}, "call-123")

    call_terminator.end_call.assert_called_once_with("call-123")


def test_get_order_status_includes_tracking_number_in_the_result() -> None:
    # get_tracking_details (below) needs this as input - the model can only
    # pass a tracking_number to it if get_order_status actually surfaces one.
    order_lookup = MagicMock()
    order_lookup.get_order_status.return_value = OrderStatusResult(
        status="shipped",
        carrier="Royal Mail",
        shipped_date="2026-08-28",
        tracking_number="VU000000000GB",
    )
    tools = build_order_status_tools(
        order_lookup=order_lookup,
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=MockTrackingLookup(),
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    result = tool.execute({"order_number": "12345"}, "call-123")

    assert '"tracking_number": "VU000000000GB"' in result


def test_get_order_status_prewarms_ship24_tracker_in_the_background_for_a_shipped_order() -> None:
    # Real incident: every get_tracking_details call in the 48h before this
    # was added failed because it was that tracking number's first-ever
    # Ship24 query, with zero head start against Ship24's documented
    # up-to-a-minute cold-tracker resolution time - see tools.py's comment
    # on this. This locks in that get_order_status itself kicks off a
    # background warm-up call for a shipped order's tracking number.
    order_lookup = MagicMock()
    order_lookup.get_order_status.return_value = OrderStatusResult(
        status="shipped",
        carrier="Royal Mail",
        shipped_date="2026-08-28",
        tracking_number="VU000000000GB",
    )
    tracking_lookup = MagicMock()
    called = threading.Event()
    tracking_lookup.get_tracking_details.side_effect = lambda *_a: called.set()
    tools = build_order_status_tools(
        order_lookup=order_lookup,
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=tracking_lookup,
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    tool.execute({"order_number": "12345"}, "call-123")

    assert called.wait(2), "expected a background Ship24 pre-warm call"
    tracking_lookup.get_tracking_details.assert_called_once_with("VU000000000GB")


def test_get_order_status_does_not_prewarm_ship24_without_a_tracking_number() -> None:
    tracking_lookup = MagicMock()
    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),  # "67890" -> processing, no tracking_number
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=tracking_lookup,
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    tool.execute({"order_number": "67890"}, "call-123")

    time.sleep(0.1)  # give a wrongly-fired background thread a chance to run
    tracking_lookup.get_tracking_details.assert_not_called()


def test_get_order_status_prewarm_failure_does_not_propagate() -> None:
    # Best-effort only - a failed pre-warm must never affect get_order_status's
    # own result or raise anywhere the caller (the LLM tool-execution loop)
    # would see it.
    order_lookup = MagicMock()
    order_lookup.get_order_status.return_value = OrderStatusResult(
        status="shipped",
        carrier="Royal Mail",
        shipped_date="2026-08-28",
        tracking_number="VU000000000GB",
    )
    tracking_lookup = MagicMock()
    called = threading.Event()

    def _raise(*_a: object) -> None:
        called.set()
        raise RuntimeError("boom")

    tracking_lookup.get_tracking_details.side_effect = _raise
    tools = build_order_status_tools(
        order_lookup=order_lookup,
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=tracking_lookup,
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    result = tool.execute({"order_number": "12345"}, "call-123")

    assert called.wait(2), "expected the background pre-warm to have run"
    assert '"status": "shipped"' in result


def test_build_order_status_tools_wires_get_tracking_details_to_the_lookup() -> None:
    tracking_lookup = MagicMock()
    tracking_lookup.get_tracking_details.return_value = TrackingDetailsResult(
        found=True,
        status_milestone="in_transit",
        latest_update="Departed regional facility",
        location="LONDON, UK",
        estimated_delivery_date="2026-09-06T18:00:00",
    )
    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=tracking_lookup,
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_tracking_details")

    result = tool.execute({"tracking_number": "VU000000000GB"}, "call-123")

    tracking_lookup.get_tracking_details.assert_called_once_with("VU000000000GB")
    assert '"found": true' in result
    assert '"status_milestone": "in_transit"' in result
    assert '"location": "LONDON, UK"' in result


def test_get_tracking_details_passes_through_the_delivered_date() -> None:
    # Separate field from estimated_delivery_date - see TrackingDetailsResult's
    # own comment for why a delivered shipment needs a distinct field
    # rather than reusing the (routinely null, once delivered) estimate.
    tracking_lookup = MagicMock()
    tracking_lookup.get_tracking_details.return_value = TrackingDetailsResult(
        found=True,
        status_milestone="delivered",
        latest_update="Delivered",
        delivered_date="2026-09-07T09:30:26Z",
    )
    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=tracking_lookup,
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_tracking_details")

    result = tool.execute({"tracking_number": "H05WYA0003058377"}, "call-123")

    # Spoken form, not Ship24's raw ISO-8601-with-time timestamp - see
    # _spoken_datetime's own docstring for the real incident this
    # prevents (the model second-guessing a value it had to parse
    # itself, appending a false "this is a placeholder" disclaimer to
    # an otherwise entirely correct answer). Prefix match, not exact -
    # same as test_get_order_status_returns_the_shipped_date_in_spoken_form's
    # own assertion below - tolerates the year suffix _spoken_datetime
    # only omits when "today" happens to be the same year as the fixture.
    assert '"delivered_date": "7 September' in result
    assert '"estimated_delivery_date": null' in result


def test_get_tracking_details_reports_not_found_without_logging_a_callback() -> None:
    # Deliberately different from get_order_status/get_product_price: the
    # caller's core need (order status) was already met by get_order_status,
    # so a tracking miss is a bonus feature not working, not an escalation.
    tracking_lookup = MagicMock()
    tracking_lookup.get_tracking_details.return_value = TrackingDetailsResult(found=False)
    callback_store = MagicMock()
    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),
        email_sender=LoggingTrackingEmailSender(),
        callback_store=callback_store,
        call_terminator=MagicMock(),
        tracking_lookup=tracking_lookup,
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_tracking_details")

    result = tool.execute({"tracking_number": "VU000000000GB"}, "call-123")

    assert '"found": false' in result
    callback_store.log_callback_request.assert_not_called()


def test_get_tracking_details_reports_failure_without_raising_or_logging_a_callback() -> None:
    tracking_lookup = MagicMock()
    tracking_lookup.get_tracking_details.side_effect = RuntimeError("boom")
    callback_store = MagicMock()
    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),
        email_sender=LoggingTrackingEmailSender(),
        callback_store=callback_store,
        call_terminator=MagicMock(),
        tracking_lookup=tracking_lookup,
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_tracking_details")

    result = tool.execute({"tracking_number": "VU000000000GB"}, "call-123")

    assert '"found": false' in result
    callback_store.log_callback_request.assert_not_called()


def test_merge_tracking_into_order_status_omits_the_separate_tracking_tool() -> None:
    # The whole point: chat should never be told about a tool it cannot
    # (and must not) call standalone - see build_order_status_tools' own
    # docstring for why get_tracking_details is folded away entirely
    # here rather than just discouraged in the tool description.
    tools = build_order_status_tools(
        order_lookup=MockOrderLookup(),
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=MockTrackingLookup(),
        session_store=MagicMock(),
        merge_tracking_into_order_status=True,
    )

    assert [t.name for t in tools] == [
        "get_order_status",
        "send_tracking_email",
        "log_callback_request",
        "end_call",
    ]


def test_merge_tracking_into_order_status_enriches_a_shipped_result() -> None:
    order_lookup = MagicMock()
    order_lookup.get_order_status.return_value = OrderStatusResult(
        status="shipped", carrier="Evri", shipped_date="2026-09-08", tracking_number="H05WYA1"
    )
    tracking_lookup = MagicMock()
    tracking_lookup.get_tracking_details.return_value = TrackingDetailsResult(
        found=True, status_milestone="delivered", delivered_date="2026-09-07T09:30:26Z"
    )
    tools = build_order_status_tools(
        order_lookup=order_lookup,
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=tracking_lookup,
        session_store=MagicMock(),
        merge_tracking_into_order_status=True,
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    result = tool.execute({"order_number": "1002"}, "call-123")

    # Called synchronously as part of THIS execute() call, not fired off
    # in a background thread the way the unmerged (voice) path does -
    # confirmed by the result already containing live tracking fields
    # the instant execute() returns, with no thread/wait involved.
    tracking_lookup.get_tracking_details.assert_called_once_with("H05WYA1")
    assert '"status": "shipped"' in result
    assert '"found": true' in result
    assert '"status_milestone": "delivered"' in result
    # Spoken form - see _spoken_datetime's own docstring. Prefix match,
    # not exact, tolerates the year suffix only appearing when "today"
    # isn't the same year as the fixture.
    assert '"delivered_date": "7 September' in result


def test_merge_tracking_into_order_status_does_not_call_ship24_when_not_shipped() -> None:
    order_lookup = MagicMock()
    order_lookup.get_order_status.return_value = OrderStatusResult(status="processing")
    tracking_lookup = MagicMock()
    tools = build_order_status_tools(
        order_lookup=order_lookup,
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=tracking_lookup,
        session_store=MagicMock(),
        merge_tracking_into_order_status=True,
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    result = tool.execute({"order_number": "1005"}, "call-123")

    tracking_lookup.get_tracking_details.assert_not_called()
    assert '"status": "processing"' in result
    assert "found" not in result


def test_merge_tracking_into_order_status_degrades_gracefully_on_a_ship24_failure() -> None:
    # A Ship24 failure must not blow up the whole get_order_status call -
    # the caller's core need (order status) is still real and answerable,
    # same "tracking is a bonus, not a requirement" reasoning as the
    # unmerged _get_tracking_details tool's own error handling.
    order_lookup = MagicMock()
    order_lookup.get_order_status.return_value = OrderStatusResult(
        status="shipped", carrier="Evri", tracking_number="H05WYA1"
    )
    tracking_lookup = MagicMock()
    tracking_lookup.get_tracking_details.side_effect = RuntimeError("boom")
    tools = build_order_status_tools(
        order_lookup=order_lookup,
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=tracking_lookup,
        session_store=MagicMock(),
        merge_tracking_into_order_status=True,
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    result = tool.execute({"order_number": "1002"}, "call-123")

    assert '"status": "shipped"' in result
    assert '"found": false' in result


def test_unmerged_order_status_still_prewarms_in_the_background() -> None:
    # Confirms the merge is opt-in, not a silent behaviour change for the
    # existing (voice) caller - the pre-warm thread still fires and the
    # main call still returns immediately without waiting on it.
    order_lookup = MagicMock()
    order_lookup.get_order_status.return_value = OrderStatusResult(
        status="shipped", carrier="Evri", tracking_number="H05WYA1"
    )
    tracking_lookup = MagicMock()
    started = threading.Event()
    tracking_lookup.get_tracking_details.side_effect = lambda *_a: started.set()
    tools = build_order_status_tools(
        order_lookup=order_lookup,
        email_sender=LoggingTrackingEmailSender(),
        callback_store=MagicMock(),
        call_terminator=MagicMock(),
        tracking_lookup=tracking_lookup,
        session_store=MagicMock(),
    )
    tool = next(t for t in tools if t.name == "get_order_status")

    result = tool.execute({"order_number": "1002"}, "call-123")

    assert "found" not in result  # no merged tracking fields
    assert started.wait(2), "expected the background pre-warm to have run"


def test_mock_tracking_lookup_returns_the_known_tracking_number() -> None:
    result = MockTrackingLookup().get_tracking_details("vu111111111gb")

    assert result.found is True
    assert result.status_milestone == "in_transit"


def test_mock_tracking_lookup_returns_not_found_for_an_unknown_tracking_number() -> None:
    result = MockTrackingLookup().get_tracking_details("something else")

    assert result.found is False


def _build_knowledge_tools_with_mocks(
    knowledge_base_search: MagicMock | None = None,
    product_price_lookup: MagicMock | None = None,
    callback_store: MagicMock | None = None,
    session_store: MagicMock | None = None,
) -> list[ToolSpec]:
    return build_knowledge_tools(
        knowledge_base_search=knowledge_base_search or MagicMock(),
        product_price_lookup=product_price_lookup or MagicMock(),
        callback_store=callback_store or MagicMock(),
        session_store=session_store or MagicMock(),
    )


_STANDARD_SPECS = ProductSpecs(
    quote_rule="standard_2_per_m2", length_mm=3600, width_mm=145, price_unit="board"
)


def _pinned(**kwargs: object) -> MagicMock:
    """A product_price_lookup whose get_product_by_id returns one product."""
    lookup = MagicMock()
    lookup.get_product_by_reference.return_value = ProductPriceResult(found=True, **kwargs)  # type: ignore[arg-type]
    return lookup


def test_get_decking_quote_prices_the_pinned_product_using_the_knowledge_base_rule() -> None:
    product_price_lookup = _pinned(
        product_id="gid://shopify/Product/1",
        product_title="3.6m Woodgrain Composite Decking Board - Anthracite",
        price_gbp="29.98",
        specs=_STANDARD_SPECS,
    )
    knowledge_base_search = MagicMock()
    tools = _build_knowledge_tools_with_mocks(
        product_price_lookup=product_price_lookup, knowledge_base_search=knowledge_base_search
    )
    tool = next(t for t in tools if t.name == "get_decking_quote")

    result = tool.execute(
        {"product": "3.6m Woodgrain Composite Decking Board - Anthracite", "area_m2": 25},
        "call-123",
    )

    product_price_lookup.get_product_by_reference.assert_called_once_with(
        "3.6m Woodgrain Composite Decking Board - Anthracite"
    )
    # Never a title search: the chosen product is resolved by id.
    product_price_lookup.get_product_price.assert_not_called()
    # master_kb.txt's CEILING(area x 2), not area / (3.6 x 0.145) = 48.
    assert '"boards": 50' in result
    assert '"total_price_gbp": 1499.0' in result
    assert '"price_unit": "board"' in result
    # Dimensions no longer come from prose, so the quote makes no KB call.
    knowledge_base_search.search.assert_not_called()


def test_get_decking_quote_requires_a_product_reference() -> None:
    product_price_lookup = _pinned(product_title="Board", specs=_STANDARD_SPECS)
    tools = _build_knowledge_tools_with_mocks(product_price_lookup=product_price_lookup)
    tool = next(t for t in tools if t.name == "get_decking_quote")

    result = tool.execute({"area_m2": 25}, "call-123")

    assert '"quote_available": false' in result
    assert "product is required" in result
    product_price_lookup.get_product_by_reference.assert_not_called()


def test_get_decking_quote_prices_a_pallet_product_per_pallet_not_per_board() -> None:
    # The £2,930 listing is a 98-board pallet; pricing it per board
    # produced a £102,550 quote for 25m² on the live catalogue.
    product_price_lookup = _pinned(
        product_id="gid://shopify/Product/48",
        product_title="LeafDeck Composite Decking Board - 4.8m - [Black]",
        price_gbp="2930.00",
        specs=ProductSpecs(
            quote_rule="coverage_then_pallets",
            coverage_m2_per_board=0.72,
            boards_per_pallet=98,
            price_unit="pallet",
        ),
    )
    tools = _build_knowledge_tools_with_mocks(product_price_lookup=product_price_lookup)
    tool = next(t for t in tools if t.name == "get_decking_quote")

    result = tool.execute(
        {"product": "LeafDeck Composite Decking Board - 4.8m - [Black]", "area_m2": 25}, "call-123"
    )

    assert '"boards": 35' in result
    assert '"pallets": 1' in result
    assert '"price_unit": "pallet"' in result
    assert '"units_priced": 1' in result
    assert '"total_price_gbp": 2930.0' in result


def test_get_decking_quote_refuses_a_product_the_knowledge_base_has_no_rule_for() -> None:
    callback_store = MagicMock()
    product_price_lookup = _pinned(
        product_title="LeafDeck Composite Wide Decking Board - 3.6m - [Anthracite]",
        price_gbp="49.98",
        specs=ProductSpecs(quote_rule="no_verified_rate", length_mm=3600, width_mm=235),
    )
    tools = _build_knowledge_tools_with_mocks(
        product_price_lookup=product_price_lookup, callback_store=callback_store
    )
    tool = next(t for t in tools if t.name == "get_decking_quote")

    result = tool.execute(
        {"product": "LeafDeck Composite Wide Decking Board", "area_m2": 25}, "call-123"
    )

    assert '"quote_available": false' in result
    assert "no verified installed coverage rate" in result
    callback_store.log_callback_request.assert_called_once()


def test_get_decking_quote_records_the_quote_on_the_session() -> None:
    # A materials call has no order number at all, so without this the
    # portal's Calls page can only label the row "Unknown order".
    session_store = MagicMock()
    product_price_lookup = _pinned(product_title="Board", specs=_STANDARD_SPECS)
    tools = _build_knowledge_tools_with_mocks(
        product_price_lookup=product_price_lookup, session_store=session_store
    )
    tool = next(t for t in tools if t.name == "get_decking_quote")

    tool.execute({"product": "Board", "area_m2": 20}, "call-123")

    session_store.record_quote_sync.assert_called_once_with(call_id="call-123")


def test_get_decking_quote_reports_product_not_found() -> None:
    product_price_lookup = MagicMock()
    product_price_lookup.get_product_by_reference.return_value = ProductPriceResult(found=False)
    tools = _build_knowledge_tools_with_mocks(product_price_lookup=product_price_lookup)
    tool = next(t for t in tools if t.name == "get_decking_quote")

    result = tool.execute({"product": "Nope", "area_m2": 72}, "call-123")

    assert '"quote_available": false' in result
    assert "product not found" in result


def test_get_decking_quote_logs_a_quote_follow_up_callback_on_a_fully_successful_quote() -> None:
    # Makes every fully-successful quote trackable/chaseable/assignable on
    # the portal's Cases page by default, same "deterministic, not left to
    # the model" reasoning as the no-rule/price-unavailable logs above.
    callback_store = MagicMock()
    product_price_lookup = _pinned(product_title="Board", price_gbp="29.98", specs=_STANDARD_SPECS)
    tools = _build_knowledge_tools_with_mocks(
        product_price_lookup=product_price_lookup, callback_store=callback_store
    )
    tool = next(t for t in tools if t.name == "get_decking_quote")

    result = tool.execute({"product": "Board", "area_m2": 20}, "call-123")

    assert '"price_available": true' in result
    callback_store.log_callback_request.assert_called_once_with(
        call_id="call-123", reason="quote follow-up", order_number=None
    )


def test_get_decking_quote_logs_a_callback_when_the_quantity_is_known_but_the_price_is_not() -> (
    None
):
    callback_store = MagicMock()
    product_price_lookup = _pinned(product_title="Board", price_gbp=None, specs=_STANDARD_SPECS)
    tools = _build_knowledge_tools_with_mocks(
        product_price_lookup=product_price_lookup, callback_store=callback_store
    )
    tool = next(t for t in tools if t.name == "get_decking_quote")

    result = tool.execute({"product": "Board", "area_m2": 20}, "call-123")

    assert '"boards": 40' in result
    assert '"price_available": false' in result
    assert "price unavailable" in callback_store.log_callback_request.call_args.kwargs["reason"]


def test_get_decking_quote_reports_a_failed_lookup() -> None:
    product_price_lookup = MagicMock()
    product_price_lookup.get_product_by_reference.side_effect = RuntimeError("boom")
    tools = _build_knowledge_tools_with_mocks(product_price_lookup=product_price_lookup)
    tool = next(t for t in tools if t.name == "get_decking_quote")

    result = tool.execute({"product": "Board", "area_m2": 20}, "call-123")

    assert '"quote_available": false' in result
    assert "lookup failed" in result


def test_build_knowledge_tools_wires_search_knowledge_base_to_the_searcher() -> None:
    knowledge_base_search = MagicMock()
    knowledge_base_search.search.return_value = "some passage"
    tools = _build_knowledge_tools_with_mocks(knowledge_base_search=knowledge_base_search)
    tool = next(t for t in tools if t.name == "search_knowledge_base")

    result = tool.execute({"query": "what is the returns policy"}, "call-123")

    knowledge_base_search.search.assert_called_once_with("what is the returns policy")
    assert result == "some passage"


def test_get_product_price_tool_description_asks_for_compact_units_and_no_colour() -> None:
    # Real call, CloudWatch-confirmed (not just the transcript): two of
    # three failed get_product_price calls used spelled-out units
    # ("amphosite 3.6 meters", "amphosite decking boards 3.6 meter"),
    # which never match the real catalogue's compact "3.6m" title token -
    # the search only succeeded once the model happened to phrase it
    # "standard 3.6m board". A colour word ("amphosite"/"anthracite",
    # confirmed via an AWS Transcribe pass over the actual recording) also
    # sat in every fallback phrase pipeline/shopify.py's _search_phrases
    # tried, since that function only drops words from the front. Steering
    # the argument itself at the tool-description level, not just in
    # SYSTEM_PROMPT prose, addresses both at the point the argument is
    # actually built.
    tools = _build_knowledge_tools_with_mocks()
    tool = next(t for t in tools if t.name == "get_product_price")
    description = tool.input_schema["properties"]["product_name"]["description"]

    assert "3.6m board" in description
    assert "Never spell out units" in description
    assert "Never include a colour or finish name" in description


def test_get_product_price_returns_product_options() -> None:
    product_price_lookup = MagicMock()
    product_price_lookup.get_product_price.return_value = ProductPriceResult(
        found=True,
        product_title="3.6m Woodgrain Composite Decking Board",
        product_id="gid://shopify/Product/1",
        product_options=[
            ProductOption("gid://shopify/Product/1", "3.6m Woodgrain Composite Decking Board"),
            ProductOption("gid://shopify/Product/2", "4.8m Composite Decking Board"),
        ],
    )
    tools = _build_knowledge_tools_with_mocks(product_price_lookup=product_price_lookup)
    tool = next(t for t in tools if t.name == "get_product_price")

    result = json.loads(tool.execute({"product_name": "composite decking"}, "call-123"))

    # Each option carries the id get_decking_quote takes, so the customer's
    # choice reaches the quote as an exact product rather than a title the
    # model retypes and a search re-resolves.
    assert result["product_options"] == [
        {
            "product_id": "gid://shopify/Product/1",
            "title": "3.6m Woodgrain Composite Decking Board",
            # No detail from a lookup that supplies none: the button shows
            # the title alone.
            "choice": "3.6m Woodgrain Composite Decking Board",
            "kind": "product",
        },
        {
            "product_id": "gid://shopify/Product/2",
            "title": "4.8m Composite Decking Board",
            "choice": "4.8m Composite Decking Board",
            "kind": "product",
        },
    ]
    assert result["product_id"] == "gid://shopify/Product/1"


def test_build_knowledge_tools_wires_get_product_price_to_the_lookup() -> None:
    product_price_lookup = MagicMock()
    product_price_lookup.get_product_price.return_value = ProductPriceResult(
        found=True, product_title="Standard Decking Board", price_gbp="34.99", in_stock=True
    )
    callback_store = MagicMock()
    tools = _build_knowledge_tools_with_mocks(
        product_price_lookup=product_price_lookup, callback_store=callback_store
    )
    tool = next(t for t in tools if t.name == "get_product_price")

    result = tool.execute({"product_name": "standard decking board"}, "call-123")

    product_price_lookup.get_product_price.assert_called_once_with("standard decking board")
    assert '"found": true' in result
    assert '"price_gbp": "34.99"' in result
    # A found product needs no escalation.
    callback_store.log_callback_request.assert_not_called()


def test_get_product_price_logs_a_callback_automatically_on_not_found() -> None:
    # Reliability check, same reasoning as get_order_status's equivalent
    # test - this must not depend on the model separately calling
    # log_callback_request.
    product_price_lookup = MagicMock()
    product_price_lookup.get_product_price.return_value = ProductPriceResult(found=False)
    callback_store = MagicMock()
    tools = _build_knowledge_tools_with_mocks(
        product_price_lookup=product_price_lookup, callback_store=callback_store
    )
    tool = next(t for t in tools if t.name == "get_product_price")

    result = tool.execute({"product_name": "nonexistent product"}, "call-123")

    assert '"found": false' in result
    callback_store.log_callback_request.assert_called_once_with(
        call_id="call-123", reason="product not found: nonexistent product", order_number=None
    )


def test_get_product_price_logs_a_callback_and_reports_failure_when_the_lookup_raises() -> None:
    product_price_lookup = MagicMock()
    product_price_lookup.get_product_price.side_effect = RuntimeError("boom")
    callback_store = MagicMock()
    tools = _build_knowledge_tools_with_mocks(
        product_price_lookup=product_price_lookup, callback_store=callback_store
    )
    tool = next(t for t in tools if t.name == "get_product_price")

    result = tool.execute({"product_name": "standard decking board"}, "call-123")

    assert '"found": false' in result
    callback_store.log_callback_request.assert_called_once_with(
        call_id="call-123",
        reason="product price lookup failed: standard decking board",
        order_number=None,
    )


def test_mock_product_price_lookup_returns_the_known_product() -> None:
    result = MockProductPriceLookup().get_product_price("Standard Decking Board")

    assert result.found is True
    assert result.price_gbp == "34.99"


def test_mock_product_price_lookup_returns_not_found_for_an_unknown_product() -> None:
    result = MockProductPriceLookup().get_product_price("something else entirely")

    assert result.found is False


def test_callback_store_logs_one_row_per_call_and_reason() -> None:
    # Real incident: one caller asking about a missing order produced FOUR
    # identical "order not found" rows - three from _get_order_status
    # auto-logging while the model retried the same lookup, and a fourth
    # from the model calling log_callback_request itself. Whoever works the
    # Escalations queue wants one entry to action, not a count of retries.
    written: list[dict] = []

    class FakeTable:
        def put_item(self, Item, ConditionExpression=None):  # noqa: N803 - boto3's kwarg name
            if any(w["request_id"] == Item["request_id"] for w in written):
                raise RuntimeError("ConditionalCheckFailedException")
            written.append(Item)

    store = CallbackStore.__new__(CallbackStore)
    store._table = FakeTable()  # type: ignore[attr-defined]

    for _ in range(3):
        store.log_callback_request(call_id="CA1", reason="order not found", order_number="1004")
    # The model's own duplicate, carrying a different (corrupted) number.
    store.log_callback_request(call_id="CA1", reason="order not found", order_number="100004")

    assert len(written) == 1, f"expected one row, got {len(written)}"
    # The first write wins, which is the one with the correct number - later
    # attempts are retries and on a real call carried a corrupted value.
    assert written[0]["order_number"] == "1004"


def test_callback_store_still_logs_genuinely_different_reasons() -> None:
    written: list[dict] = []

    class FakeTable:
        def put_item(self, Item, ConditionExpression=None):  # noqa: N803
            if any(w["request_id"] == Item["request_id"] for w in written):
                raise RuntimeError("ConditionalCheckFailedException")
            written.append(Item)

    store = CallbackStore.__new__(CallbackStore)
    store._table = FakeTable()  # type: ignore[attr-defined]

    store.log_callback_request(call_id="CA1", reason="order not found", order_number="1004")
    store.log_callback_request(call_id="CA1", reason="caller asked for a human", order_number=None)

    assert len(written) == 2, "different reasons are different callbacks"


def _variant_lookup() -> MockProductPriceLookup:
    """A product sold in several colours, shaped like the real 3.6m board."""

    class _Lookup(MockProductPriceLookup):
        def get_product_by_reference(self, reference: str) -> ProductPriceResult:
            return ProductPriceResult(
                found=True,
                product_id="gid://shopify/Product/1",
                product_title="LeafDeck Composite Decking Board - 3.6m",
                variant_id="57255200194900",
                price_gbp="29.98",
                in_stock=True,
                specs=ProductSpecs(quote_rule="standard_2_per_m2"),
                variants=[
                    ProductVariant("57255200194900", "Black", "DB-36-BLK", "29.98", True),
                    ProductVariant(
                        "57255200227668", "Anthracite", "DB-36-ANT", "29.98", True, "T020964"
                    ),
                    ProductVariant("57255200260436", "Sliver", "DB-36-SLV", "29.98", True),
                ],
            )

    return _Lookup()


def _quote_tool_for(lookup: ProductPriceLookup) -> ToolSpec:
    tools = build_knowledge_tools(
        knowledge_base_search=MagicMock(),
        product_price_lookup=lookup,
        callback_store=MagicMock(),
        session_store=MagicMock(),
    )
    return next(t for t in tools if t.name == "get_decking_quote")


def test_a_multi_colour_product_refuses_to_quote_until_a_colour_is_chosen() -> None:
    # Enforced in code, not in the prompt. The cart offer carries a
    # variant id, so quoting the first variant would put Black in the
    # basket of a customer who asked for Anthracite - silently.
    tool = _quote_tool_for(_variant_lookup())

    result = json.loads(tool.execute({"product": "x", "area_m2": 25}, "session-1"))

    assert result["quote_available"] is False
    assert result["error"] == "variant_required"
    assert result["variant_options"] == ["Black", "Anthracite", "Sliver"]


def test_the_chosen_colour_is_what_gets_priced_and_added() -> None:
    tool = _quote_tool_for(_variant_lookup())

    result = json.loads(
        tool.execute({"product": "x", "area_m2": 25, "variant": "Anthracite"}, "session-1")
    )

    assert result["quote_available"] is True
    assert result["variant"] == "Anthracite"
    assert result["variant_id"] == "57255200227668"
    assert result["sku"] == "DB-36-ANT"
    assert result["order_code"] == "T020964"
    # Numeric, without Shopify's gid prefix - what TradePrice takes.
    assert result["product_id"] == "1"
    assert result["boards"] == 50


def test_a_colour_that_is_not_offered_is_refused_rather_than_approximated() -> None:
    # "Silver" must NOT resolve to the store's own "Sliver" typo. Picking
    # the closest colour is how the wrong physical product reaches a
    # basket, and the customer can tap the right one from the list.
    tool = _quote_tool_for(_variant_lookup())

    result = json.loads(
        tool.execute({"product": "x", "area_m2": 25, "variant": "Silver"}, "session-1")
    )

    assert result["quote_available"] is False
    assert result["error"] == "variant_not_matched"
    assert "Sliver" in result["variant_options"]


def test_a_single_variant_product_still_quotes_without_being_asked_a_colour() -> None:
    tool = _quote_tool_for(MockProductPriceLookup())

    result = json.loads(
        tool.execute({"product": "Standard Decking Board", "area_m2": 25}, "session-1")
    )

    assert result["quote_available"] is True


def test_product_lookup_tells_the_model_not_to_ask_for_the_area_yet() -> None:
    # Reported twice from real sessions: "Is this the one you're after?
    # And what area are you looking to cover?" - both questions in one
    # message, before the customer had confirmed anything. The system
    # prompt said not to and did not hold, so the instruction now travels
    # with the result the model is actually reading.
    tools = build_knowledge_tools(
        knowledge_base_search=MagicMock(),
        product_price_lookup=MockProductPriceLookup(),
        callback_store=MagicMock(),
        session_store=MagicMock(),
    )
    lookup = next(t for t in tools if t.name == "get_product_price")

    result = json.loads(lookup.execute({"product_name": "standard decking board"}, "session-1"))

    assert result["found"] is True
    assert "Do not ask for the area in the same message" in result["next_step"]


def test_a_not_found_product_carries_no_next_step() -> None:
    tools = build_knowledge_tools(
        knowledge_base_search=MagicMock(),
        product_price_lookup=MockProductPriceLookup(),
        callback_store=MagicMock(),
        session_store=MagicMock(),
    )
    lookup = next(t for t in tools if t.name == "get_product_price")

    result = json.loads(lookup.execute({"product_name": "nothing like this"}, "session-1"))

    assert result["found"] is False
    assert result["next_step"] is None


class _TrimLookup(MockProductPriceLookup):
    def get_product_by_reference(self, reference: str) -> ProductPriceResult:
        return ProductPriceResult(
            found=True,
            product_id="gid://shopify/Product/7",
            product_title="LeafDeck Composite Decking Bullnose Edge Trim - 2.2m - [Black]",
            variant_id="1",
            price_gbp="19.98",
            specs=ProductSpecs(quote_rule="lineal_trim", length_mm=2200),
            variants=[ProductVariant("1", "Default Title", "LT-22-BLK", "19.98", True)],
        )


def test_a_trim_quote_is_counted_and_priced_in_trims() -> None:
    callbacks = MagicMock()
    tools = build_knowledge_tools(MagicMock(), _TrimLookup(), callbacks, MagicMock())
    tool = next(t for t in tools if t.name == "get_decking_quote")

    result = json.loads(tool.execute({"product": "x", "lineal_m": 8}, "session-1"))

    assert result["quote_available"] is True
    assert (result["quantity"], result["unit"]) == (4, "trim")
    assert result["price_unit"] == "trim"
    assert result["total_price_gbp"] == 79.92
    assert result["boards"] is None


def test_a_trim_without_a_length_asks_and_logs_no_callback() -> None:
    # A question for the customer, not a catalogue gap - so nobody on the
    # team should get a callback row for it.
    callbacks = MagicMock()
    tools = build_knowledge_tools(MagicMock(), _TrimLookup(), callbacks, MagicMock())
    tool = next(t for t in tools if t.name == "get_decking_quote")

    result = json.loads(tool.execute({"product": "x"}, "session-1"))

    assert result["quote_available"] is False
    assert result["needs"] == "lineal_m"
    callbacks.log_callback_request.assert_not_called()


_TRIMS = (
    "LeafDeck Composite Decking L Trim - 3.6m",
    "LeafDeck Composite Decking Bullnose Edge Trim - 2.2m",
)


def _board_lookup(edge_trims: tuple[str, ...]) -> MockProductPriceLookup:
    class _Lookup(MockProductPriceLookup):
        def get_product_by_reference(self, reference: str) -> ProductPriceResult:
            return ProductPriceResult(
                found=True,
                product_id="gid://shopify/Product/1",
                product_title="LeafDeck Composite Decking Board - 3.6m",
                variant_id="1",
                price_gbp="29.98",
                specs=ProductSpecs(quote_rule="standard_2_per_m2", edge_trims=edge_trims),
                variants=[ProductVariant("1", "Default Title", "DB-36-BLK", "29.98", True)],
            )

    return _Lookup()


def _quote(lookup: ProductPriceLookup, input_: dict) -> dict:
    tools = build_knowledge_tools(MagicMock(), lookup, MagicMock(), MagicMock())
    tool = next(t for t in tools if t.name == "get_decking_quote")
    return json.loads(tool.execute({"product": "x", **input_}, "session-1"))


def test_a_board_quote_offers_the_trims_that_board_is_recorded_to_take() -> None:
    # The brief, section 7: work through the accessories, starting with
    # exposed edges - one finish per edge.
    result = _quote(_board_lookup(_TRIMS), {"area_m2": 25})

    assert result["quote_available"] is True
    assert result["edge_trim_options"] == list(_TRIMS)
    assert "exposed" in result["next_step"]
    assert "never both on the same edge" in result["next_step"]
    assert "No trims needed" in result["next_step"]


def test_a_board_with_no_recorded_trims_is_offered_none() -> None:
    # Not carried across from another range: "Do not transfer an
    # installation rule from one product range to another without
    # confirmation."
    result = _quote(_board_lookup(()), {"area_m2": 25})

    assert result["quote_available"] is True
    assert result["next_step"] is None
    assert result["edge_trim_options"] is None


def test_a_trim_quote_does_not_suggest_more_trims() -> None:
    result = _quote(_TrimLookup(), {"lineal_m": 8})

    assert result["quote_available"] is True
    assert result["next_step"] is None


def _single(specs: ProductSpecs, price: str, handle: str | None = None) -> MockProductPriceLookup:
    class _Lookup(MockProductPriceLookup):
        def get_product_by_reference(self, reference: str) -> ProductPriceResult:
            return ProductPriceResult(
                found=True,
                product_id="gid://shopify/Product/9",
                product_title=reference,
                variant_id="9",
                price_gbp=price,
                specs=specs,
                variants=[ProductVariant("9", "Default Title", "BS-15-ANT", price, True)],
                product_handle=handle,
            )

    return _Lookup()


_END_POST_RANGE = "LeafRail Composite Balustrade End Post Kit"


def test_a_balustrade_run_is_quoted_in_kits_and_offers_the_end_post() -> None:
    # master_kb.txt bal_quote: "6m / 1.5m = 4 kits", and bal_end_post:
    # "an end post is required to complete a balustrade run".
    specs = ProductSpecs(quote_rule="balustrade_kits", length_mm=1500, end_post=_END_POST_RANGE)

    result = _quote(_single(specs, "299.98"), {"lineal_m": 6})

    assert (result["quantity"], result["unit"]) == (4, "kit")
    assert result["total_price_gbp"] == 1199.92
    assert result["end_post_option"] == _END_POST_RANGE
    assert "End Post Kit" in result["next_step"]
    assert "same colour" in result["next_step"]


def test_an_end_post_is_quoted_per_run() -> None:
    result = _quote(_single(ProductSpecs(quote_rule="end_post_per_run"), "99.98"), {"runs": 1})

    assert (result["quantity"], result["unit"]) == (1, "kit")
    assert result["total_price_gbp"] == 99.98
    # The end post itself names no further end post.
    assert result["next_step"] is None


def test_a_fractional_run_count_is_asked_again_not_rounded() -> None:
    result = _quote(_single(ProductSpecs(quote_rule="end_post_per_run"), "99.98"), {"runs": 1.5})

    assert result["quote_available"] is False
    assert result["needs"] == "runs"


def test_a_wall_is_quoted_in_panels_from_width_and_height() -> None:
    specs = ProductSpecs(quote_rule="panel_grid", length_mm=500, width_mm=500)

    result = _quote(_single(specs, "49.98"), {"width_m": 2, "height_m": 2})

    assert (result["quantity"], result["unit"]) == (16, "panel")
    assert (result["width_m"], result["height_m"]) == (2, 2)


def test_a_wall_given_an_area_asks_for_both_sides() -> None:
    specs = ProductSpecs(quote_rule="panel_grid", length_mm=1000, width_mm=1000)

    result = _quote(_single(specs, "119.98"), {"area_m2": 6})

    assert result["quote_available"] is False
    assert result["needs"] == "width_m and height_m"


def test_a_quote_carries_the_product_page_and_installation_guide() -> None:
    specs = ProductSpecs(
        quote_rule="balustrade_kits",
        length_mm=1500,
        installation_guide_url="https://example.com/balustrade-guide.pdf",
    )

    result = _quote(_single(specs, "299.98", handle="composite-balustrade-kit"), {"lineal_m": 3})

    assert result["product_handle"] == "composite-balustrade-kit"
    assert result["installation_guide_url"] == "https://example.com/balustrade-guide.pdf"


# --- which outcomes become work for a person (CallbackPolicy) ----------------

_CHAT_POLICY_HOOK: list[str] = []
_CHAT_POLICY = CallbackPolicy(
    log_quote_follow_ups=False,
    log_recoverable_misses=False,
    on_team_follow_up=_CHAT_POLICY_HOOK.append,
)


def _knowledge(
    lookup: ProductPriceLookup, policy: CallbackPolicy | None = None
) -> tuple[dict, MagicMock]:
    callbacks = MagicMock()
    kwargs = {"callback_policy": policy} if policy is not None else {}
    tools = build_knowledge_tools(MagicMock(), lookup, callbacks, MagicMock(), **kwargs)
    return {t.name: t for t in tools}, callbacks


def _reasons(callbacks: MagicMock) -> list[str]:
    return [c.kwargs["reason"] for c in callbacks.log_callback_request.call_args_list]


def test_the_phone_agent_still_logs_every_priced_quote() -> None:
    tools, callbacks = _knowledge(
        _single(ProductSpecs(quote_rule="balustrade_kits", length_mm=1500), "299.98")
    )

    tools["get_decking_quote"].execute({"product": "x", "lineal_m": 6}, "call-1")

    assert _reasons(callbacks) == ["quote follow-up"]


def test_the_chat_logs_no_callback_for_a_priced_quote() -> None:
    # A quote is a sales lead the portal works out from the conversation
    # itself - logging one per quote filled the team's queue with them.
    tools, callbacks = _knowledge(
        _single(ProductSpecs(quote_rule="balustrade_kits", length_mm=1500), "299.98"), _CHAT_POLICY
    )

    result = json.loads(tools["get_decking_quote"].execute({"product": "x", "lineal_m": 6}, "s-1"))

    assert result["quote_available"] is True
    assert _reasons(callbacks) == []


def test_the_chat_logs_no_callback_for_a_product_it_did_not_find() -> None:
    # Often a typo the customer corrects a turn later.
    lookup = MagicMock()
    lookup.get_product_price.return_value = ProductPriceResult(found=False)
    tools, callbacks = _knowledge(lookup, _CHAT_POLICY)

    tools["get_product_price"].execute({"product_name": "decking bords"}, "s-1")

    assert _reasons(callbacks) == []


def test_a_dead_end_is_still_logged_and_asks_how_to_reach_the_customer() -> None:
    # The bot has told them the team will confirm, so someone has to.
    _CHAT_POLICY_HOOK.clear()
    tools, callbacks = _knowledge(
        _single(ProductSpecs(quote_rule="no_verified_rate"), "49.98"), _CHAT_POLICY
    )

    result = json.loads(
        tools["get_decking_quote"].execute({"product": "Wide Board", "area_m2": 20}, "s-9")
    )

    assert result["quote_available"] is False
    assert _reasons(callbacks) == ["no verified coverage rule for product: Wide Board"]
    assert _CHAT_POLICY_HOOK == ["s-9"]


def test_a_failing_follow_up_hook_never_breaks_the_reply() -> None:
    def broken(_: str) -> None:
        raise RuntimeError("dynamo down")

    tools, _ = _knowledge(
        _single(ProductSpecs(quote_rule="no_verified_rate"), "49.98"),
        CallbackPolicy(on_team_follow_up=broken),
    )

    result = json.loads(tools["get_decking_quote"].execute({"product": "x", "area_m2": 20}, "s-1"))

    assert result["quote_available"] is False


def test_the_chat_logs_no_callback_for_an_order_it_did_not_find() -> None:
    callbacks = MagicMock()
    lookup = MagicMock()
    lookup.get_order_status.return_value = OrderStatusResult(status="not_found")
    tools = build_order_status_tools(
        lookup,
        LoggingTrackingEmailSender(),
        callbacks,
        MagicMock(),
        MockTrackingLookup(),
        MagicMock(),
        callback_policy=_CHAT_POLICY,
    )
    order = next(t for t in tools if t.name == "get_order_status")

    order.execute({"order_number": "9999"}, "s-1")

    assert _reasons(callbacks) == []
