import unittest
from unittest.mock import patch

import requests

from src.web.geocoding import GeocoderUnavailable, ReverseGeocoder


class GeocodingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.geocoder = ReverseGeocoder("https://example.com/reverse")

    @patch("src.web.geocoding.requests.get")
    async def test_format_address_and_cache_result(self, get):
        response = get.return_value
        response.status_code = 200
        response.json.return_value = {
            "display_name": "Полный адрес",
            "address": {"road": "улица Максима Рыльского", "house_number": "10", "city": "Уфа"},
        }
        expected = "улица Максима Рыльского, 10, Уфа"
        self.assertEqual(await self.geocoder.lookup(54.770570, 56.067744), expected)
        self.assertEqual(await self.geocoder.lookup(54.770570, 56.067744), expected)
        get.assert_called_once()
        self.assertEqual(get.call_args.kwargs["params"]["accept-language"], "ru")

    @patch("src.web.geocoding.requests.get")
    async def test_no_address_is_cached(self, get):
        get.return_value.status_code = 404
        self.assertIsNone(await self.geocoder.lookup(0, 0))
        self.assertIsNone(await self.geocoder.lookup(0, 0))
        get.assert_called_once()

    @patch("src.web.geocoding.requests.get", side_effect=requests.Timeout())
    async def test_temporary_failure_pauses_requests(self, get):
        with self.assertRaises(GeocoderUnavailable):
            await self.geocoder.lookup(54.77, 56.06)
        with self.assertRaises(GeocoderUnavailable):
            await self.geocoder.lookup(54.78, 56.07)
        get.assert_called_once()
