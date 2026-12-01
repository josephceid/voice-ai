import json
import logging
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from functools import cache
from typing import Any

import boto3

logger = logging.getLogger(__name__)

_API_VERSION = "2026-07"
_TOKEN_REFRESH_MARGIN_SECONDS = 60


@dataclass
class CachedToken:
    access_token: str
    expires_at: float


class Shopify:
    def __init__(self, shop_domain: str, client_id: str, client_secret: str):
        self.shop_domain = shop_domain
        self.client_id = client_id
        self.client_secret = client_secret
        self._cached_token: CachedToken | None = None

    def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"https://{self.shop_domain}/admin/api/{_API_VERSION}/graphql.json",
            data=json.dumps({"query": query, "variables": variables}).encode(),
            headers={
                "X-Shopify-Access-Token": self._access_token(),
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request) as response:  # noqa: S310
            body = json.loads(response.read())
        if "errors" in body:
            raise RuntimeError(f"Shopify GraphQL error: {body['errors']}")
        return body["data"]

    def _access_token(self) -> str:
        if self._cached_token is None or time.time() >= self._cached_token.expires_at:
            self._cached_token = self._fetch_access_token()
        return self._cached_token.access_token

    def _fetch_access_token(self) -> CachedToken:
        request = urllib.request.Request(
            f"https://{self.shop_domain}/admin/oauth/access_token",
            data=urllib.parse.urlencode(
                {
                    "grant_type": "client_credentials",
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                }
            ).encode(),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:  # noqa: S310
            body = json.loads(response.read())
        logger.info("Refreshed Shopify access token")
        return CachedToken(
            access_token=body["access_token"],
            expires_at=time.time() + body["expires_in"] - _TOKEN_REFRESH_MARGIN_SECONDS,
        )


@cache
def shopify() -> Shopify:
    secrets = boto3.client("secretsmanager")
    secret_id = os.environ["SHOPIFY_CREDENTIALS_SECRET_ID"]
    credentials = json.loads(secrets.get_secret_value(SecretId=secret_id)["SecretString"])
    return Shopify(
        shop_domain=credentials["shop_domain"],
        client_id=credentials["client_id"],
        client_secret=credentials["client_secret"],
    )
