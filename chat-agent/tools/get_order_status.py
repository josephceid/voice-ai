import json
import logging
from dataclasses import asdict, dataclass
from typing import Any, Literal

from strands import tool

from shopify import shopify

logger = logging.getLogger(__name__)

_ORDER_STATUS_QUERY = """
query($searchQuery: String!) {
  orders(first: 1, query: $searchQuery) {
    edges {
      node {
        name
        displayFulfillmentStatus
        fulfillments(first: 1) {
          createdAt
          displayStatus
          deliveredAt
          estimatedDeliveryAt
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


@dataclass
class OrderStatusResult:
    status: Literal["shipped", "processing", "not_found"]
    carrier: str | None = None
    shipped_date: str | None = None
    tracking_number: str | None = None
    delivery_status: str | None = None
    delivered_date: str | None = None
    estimated_delivery_date: str | None = None


# Shopify only reaches these once a carrier reports progress; anything else
# (FULFILLED, LABEL_PRINTED, ...) says nothing about where the parcel is.
_CARRIER_DISPLAY_STATUSES = {
    "IN_TRANSIT",
    "OUT_FOR_DELIVERY",
    "ATTEMPTED_DELIVERY",
    "DELIVERED",
    "NOT_DELIVERED",
    "READY_FOR_PICKUP",
    "PICKED_UP",
    "FAILURE",
}


def _order_status(order_number: str) -> OrderStatusResult:
    normalized = "".join(ch for ch in order_number if ch.isalnum()).upper()
    data = shopify().graphql(_ORDER_STATUS_QUERY, {"searchQuery": f"name:{normalized}"})
    logger.info("Shopify response: %s", json.dumps(data))
    edges = data["orders"]["edges"]
    if not edges:
        return OrderStatusResult(status="not_found")

    node = edges[0]["node"]
    # Every non-FULFILLED status means it hasn't shipped yet.
    if node.get("displayFulfillmentStatus") != "FULFILLED":
        return OrderStatusResult(status="processing")

    result = OrderStatusResult(status="shipped")
    fulfillments = node.get("fulfillments") or []
    if fulfillments:
        fulfillment = fulfillments[0]
        tracking_info = fulfillment.get("trackingInfo") or []
        if tracking_info:
            result.carrier = tracking_info[0].get("company")
            result.tracking_number = tracking_info[0].get("number")
        if fulfillment.get("createdAt"):
            result.shipped_date = fulfillment["createdAt"][:10]
        if fulfillment.get("displayStatus") in _CARRIER_DISPLAY_STATUSES:
            result.delivery_status = fulfillment["displayStatus"].lower()
        if fulfillment.get("deliveredAt"):
            result.delivered_date = fulfillment["deliveredAt"][:10]
        if fulfillment.get("estimatedDeliveryAt"):
            result.estimated_delivery_date = fulfillment["estimatedDeliveryAt"][:10]
    return result


@tool
def get_order_status(order_number: str) -> dict[str, Any]:
    """Look up the status of an order by its order number."""
    logger.info("Looking up order status for order number: %s", order_number)
    return {"order_number": order_number, **asdict(_order_status(order_number))}
