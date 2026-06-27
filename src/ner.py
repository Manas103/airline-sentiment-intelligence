"""Airline-domain named entity recognition using regex + gazetteer matching."""
import re
from typing import Dict, List, Tuple

# IATA codes for 50 busiest US + international airports
AIRPORT_CODES = {
    "ATL", "LAX", "ORD", "DFW", "DEN", "JFK", "SFO", "SEA", "LAS", "MCO",
    "EWR", "CLT", "PHX", "MIA", "IAH", "BOS", "MSP", "DTW", "FLL", "LGA",
    "BWI", "SLC", "SAN", "DCA", "MDW", "TPA", "PDX", "HNL", "STL", "BNA",
    "AUS", "DAL", "RDU", "PHL", "MCI", "OAK", "SMF", "SJC", "IND", "JAX",
    "LHR", "CDG", "AMS", "FRA", "DXB", "NRT", "HKG", "SIN", "ICN", "CAN",
}

# Carrier name → IATA code
CARRIER_MAP = {
    "delta": "DL", "united": "UA", "american": "AA", "southwest": "WN",
    "alaska": "AS", "jetblue": "B6", "spirit": "NK", "frontier": "F9",
    "allegiant": "G4", "sun country": "SY", "hawaiian": "HA", "breeze": "MX",
}

FLIGHT_RE = re.compile(
    r"\b([A-Z]{2}\d{1,4}|"        # standard IATA: DL123, UA4501
    r"(?:flight|flt\.?)\s*#?\s*([A-Z]{0,2}\d{3,4}))\b",
    re.IGNORECASE,
)
AIRPORT_RE = re.compile(r"\b([A-Z]{3})\b")
DATE_RE = re.compile(
    r"\b(\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"        # 06/25, 6-25-2026
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:,?\s+\d{4})?)\b",
    re.IGNORECASE,
)
DELAY_RE = re.compile(
    r"\b(\d+)\s*[-–]?\s*(?:hour|hr|minute|min)s?\s+delay\b",
    re.IGNORECASE,
)


def extract_entities(text: str) -> Dict[str, List]:
    """Extract airline-domain entities from a review string.

    Returns:
        {
          "flights": ["DL123", "UA4501"],
          "airports": ["ATL", "JFK"],
          "carriers": ["Delta", "United"],
          "dates": ["June 25", "06/25/2026"],
          "delays": ["3 hour delay", "45 minute delay"],
        }
    """
    flights = []
    for m in FLIGHT_RE.finditer(text):
        token = (m.group(2) or m.group(1)).upper()
        flights.append(token)

    airports = []
    for m in AIRPORT_RE.finditer(text):
        code = m.group(1).upper()
        if code in AIRPORT_CODES:
            airports.append(code)

    carriers = []
    text_lower = text.lower()
    for name, _ in CARRIER_MAP.items():
        if name in text_lower:
            # Recover original capitalization from text
            idx = text_lower.index(name)
            carriers.append(text[idx: idx + len(name)].title())

    dates = [m.group(0) for m in DATE_RE.finditer(text)]
    delays = [m.group(0) for m in DELAY_RE.finditer(text)]

    return {
        "flights": list(dict.fromkeys(flights)),
        "airports": list(dict.fromkeys(airports)),
        "carriers": list(dict.fromkeys(carriers)),
        "dates": list(dict.fromkeys(dates)),
        "delays": list(dict.fromkeys(delays)),
    }


def entity_summary(entities: Dict[str, List]) -> str:
    """Human-readable one-liner summary of extracted entities."""
    parts = []
    if entities["carriers"]:
        parts.append("Carrier: " + ", ".join(entities["carriers"]))
    if entities["flights"]:
        parts.append("Flight: " + ", ".join(entities["flights"]))
    if len(entities["airports"]) >= 2:
        parts.append(f"Route: {entities['airports'][0]} → {entities['airports'][1]}")
    elif entities["airports"]:
        parts.append("Airport: " + entities["airports"][0])
    if entities["delays"]:
        parts.append("Delay: " + entities["delays"][0])
    if entities["dates"]:
        parts.append("Date: " + entities["dates"][0])
    return " | ".join(parts) if parts else "(no entities found)"
