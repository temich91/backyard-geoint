"""Ограниченные по частоте запросы к совместимому с Nominatim геокодеру."""

import asyncio
from collections import OrderedDict
from time import monotonic

import requests


class GeocoderUnavailable(Exception):
    pass


def _format_address(data: dict) -> str | None:
    if not isinstance(data, dict):
        raise ValueError("Ожидался ответ геокодера в формате JSON-объекта")
    parts = data.get("address")
    if isinstance(parts, dict):
        street = parts.get("road") or parts.get("pedestrian") or parts.get("square")
        if isinstance(street, str) and street:
            locality = next((parts[key] for key in ("city", "town", "village", "municipality") if parts.get(key)), None)
            return ", ".join(part for part in (street, parts.get("house_number"), locality) if isinstance(part, str) and part)
    name = data.get("display_name")
    return name if isinstance(name, str) and name else None


class ReverseGeocoder:
    def __init__(self, url: str):
        self._url = url
        self._lock = asyncio.Lock()
        self._cache: OrderedDict[tuple[str, str], str | None] = OrderedDict()
        self._next_request = 0.0
        self._unavailable_until = 0.0

    def _fetch(self, lat: str, lon: str) -> str | None:
        response = requests.get(
            self._url,
            params={"lat": lat, "lon": lon, "format": "jsonv2", "addressdetails": 1, "accept-language": "ru"},
            headers={"User-Agent": "BackyardGeoInt/1.0 (visual place recognition demo)"},
            timeout=(3, 5),
        )
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return _format_address(response.json())

    async def lookup(self, lat: float, lon: float) -> str | None:
        key = (f"{lat:.6f}", f"{lon:.6f}")
        async with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            if monotonic() < self._unavailable_until:
                raise GeocoderUnavailable
            await asyncio.sleep(max(0, self._next_request - monotonic()))
            self._next_request = monotonic() + 1.1
            try:
                address = await asyncio.to_thread(self._fetch, *key)
            except (requests.RequestException, ValueError) as exc:
                self._unavailable_until = monotonic() + 60
                raise GeocoderUnavailable from exc
            self._cache[key] = address
            if len(self._cache) > 4096:
                self._cache.popitem(last=False)
            return address
