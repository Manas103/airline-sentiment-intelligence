"""Generate synthetic airline customer review dataset with sentiment + topic labels."""
import random
import pandas as pd
import numpy as np

random.seed(42)
np.random.seed(42)

CARRIERS = ["Delta", "United", "American", "Southwest", "Alaska", "JetBlue", "Spirit"]
AIRPORTS = ["ATL", "JFK", "LAX", "ORD", "DFW", "DEN", "SFO", "SEA", "MIA", "BOS",
            "LGA", "EWR", "PHX", "MSP", "DTW", "CLT", "LAS", "MCO", "PHL", "SLC"]

TEMPLATES = {
    "positive_service": [
        "The crew on {carrier} flight {flight} from {orig} to {dest} was absolutely wonderful. {extra}",
        "Excellent service on my {carrier} {flight} today! {extra}",
        "Flight attendants on {carrier} were so professional and kind. {extra}",
        "Really impressed with {carrier}'s service from {orig} to {dest}. {extra}",
        "The cabin crew on flight {flight} deserves recognition. {extra}",
    ],
    "positive_comfort": [
        "Comfortable seats and plenty of legroom on {carrier} {flight}. {extra}",
        "New aircraft on the {orig}-{dest} route, very clean and modern. {extra}",
        "The entertainment system on {carrier} kept me entertained the whole flight. {extra}",
        "Smooth, comfortable ride on {carrier} from {orig}. {extra}",
        "Really enjoyed the upgraded seating on {carrier} flight {flight}. {extra}",
    ],
    "positive_boarding": [
        "Boarding was super smooth and efficient at {orig}. {extra}",
        "{carrier} {flight} departed {orig} on time and boarding was organized. {extra}",
        "Quick and easy boarding process at {orig} for flight {flight}. {extra}",
        "Impressed by how fast we boarded {carrier} {flight}. {extra}",
    ],
    "positive_food": [
        "The meal service on {carrier} was surprisingly good for a domestic flight. {extra}",
        "Great snack options on {carrier} {flight} today! {extra}",
        "Really enjoyed the food on {carrier} from {orig} to {dest}. {extra}",
    ],
    "neutral_general": [
        "Flight {flight} from {orig} to {dest} was fine. Nothing special. {extra}",
        "{carrier} did what was expected. Average experience overall. {extra}",
        "Standard experience on {carrier} from {orig}. Got there, no major issues. {extra}",
        "OK flight. {carrier} {flight} was unremarkable but functional. {extra}",
        "Nothing to complain about but nothing to praise either. {carrier} {flight}. {extra}",
    ],
    "neutral_delay": [
        "Flight {flight} was delayed 25 minutes at {orig} but they communicated well. {extra}",
        "Small delay on {carrier} {flight} from {orig}, nothing major. {extra}",
        "Slight delay boarding at {orig} but we made up time in the air. {extra}",
    ],
    "negative_delay": [
        "Flight {flight} from {orig} to {dest} was delayed 3 hours with zero communication from {carrier}. {extra}",
        "Unacceptable delay on {carrier} {flight}. Sat on the tarmac at {orig} for 2 hours with no updates. {extra}",
        "My {carrier} flight {flight} was cancelled with no rebooking help. Stranded at {orig}. {extra}",
        "4 hour delay on {carrier} from {orig} to {dest}. Missed connecting flight {flight}. {extra}",
        "Worst delay experience ever. {carrier} {flight} delayed then cancelled. {extra}",
        "{carrier} flight {flight} was supposed to leave {orig} at 8am. Left at 2pm. No vouchers, no apology. {extra}",
    ],
    "negative_service": [
        "Rude flight attendants on {carrier} flight {flight}. {extra}",
        "The crew on {carrier} {flight} was dismissive and unhelpful. {extra}",
        "Terrible customer service from {carrier} at {orig}. {extra}",
        "Staff on {carrier} flight {flight} ignored passengers for most of the flight. {extra}",
        "Never flying {carrier} again. Crew on {flight} was hostile. {extra}",
    ],
    "negative_baggage": [
        "{carrier} lost my luggage on flight {flight} from {orig}. Still missing 3 days later. {extra}",
        "Baggage was delayed 5 hours at {dest} after {carrier} {flight}. {extra}",
        "My checked bag was damaged on {carrier} flight {flight}. {extra}",
        "Never got my bag after {carrier} {flight} from {orig} to {dest}. {extra}",
    ],
    "negative_comfort": [
        "Seats on {carrier} flight {flight} are terrible. No legroom, broken tray table. {extra}",
        "Filthy aircraft on {carrier} {flight}. Tray tables sticky, seatback torn. {extra}",
        "The entertainment system was broken on {carrier} {flight} for a 5-hour flight. {extra}",
        "Cramped, uncomfortable, {carrier} {flight} was miserable from {orig} to {dest}. {extra}",
    ],
    "negative_food": [
        "No food or beverage service on a 4-hour {carrier} {flight}. Unacceptable. {extra}",
        "The snacks on {carrier} {flight} were stale and the selection was terrible. {extra}",
        "Paid for a meal on {carrier} {flight} and they ran out before reaching my row. {extra}",
    ],
}

SENTIMENT_MAP = {
    "positive_service": "positive", "positive_comfort": "positive",
    "positive_boarding": "positive", "positive_food": "positive",
    "neutral_general": "neutral", "neutral_delay": "neutral",
    "negative_delay": "negative", "negative_service": "negative",
    "negative_baggage": "negative", "negative_comfort": "negative",
    "negative_food": "negative",
}

TOPIC_MAP = {
    "positive_service": {"crew": 1, "service": 1},
    "positive_comfort": {"comfort": 1},
    "positive_boarding": {"boarding": 1},
    "positive_food": {"food": 1},
    "neutral_general": {},
    "neutral_delay": {"delay": 1},
    "negative_delay": {"delay": 1},
    "negative_service": {"crew": 1, "service": 1},
    "negative_baggage": {"baggage": 1},
    "negative_comfort": {"comfort": 1},
    "negative_food": {"food": 1},
}

EXTRAS = [
    "Would definitely fly again.",
    "Will avoid this airline in the future.",
    "Gate agents at {} were helpful.",
    "In-flight WiFi was fast.",
    "App notification kept me updated.",
    "Seat upgrade was worth it.",
    "Check-in process was seamless.",
    "Recommend upgrading to first class.",
    "Economy is really cramped these days.",
    "The lounge access was excellent.",
    "",
    "",
    "",
]

TOPICS = ["delay", "crew", "service", "food", "comfort", "boarding", "baggage"]


def _random_flight():
    carrier = random.choice(CARRIERS)
    code = random.choice(["DL", "UA", "AA", "WN", "AS", "B6", "NK"])
    num = random.randint(100, 4999)
    orig = random.choice(AIRPORTS)
    dest = random.choice([a for a in AIRPORTS if a != orig])
    flight = f"{code}{num}"
    extra = random.choice(EXTRAS).format(random.choice(AIRPORTS)) if "{}" in random.choice(EXTRAS) else random.choice(EXTRAS)
    return carrier, flight, orig, dest, extra


def generate(n=15000):
    weights = {
        "positive_service": 0.12, "positive_comfort": 0.10,
        "positive_boarding": 0.09, "positive_food": 0.06,
        "neutral_general": 0.10, "neutral_delay": 0.05,
        "negative_delay": 0.15, "negative_service": 0.13,
        "negative_baggage": 0.08, "negative_comfort": 0.07,
        "negative_food": 0.05,
    }
    categories = list(weights.keys())
    probs = list(weights.values())

    rows = []
    for _ in range(n):
        cat = random.choices(categories, weights=probs)[0]
        template = random.choice(TEMPLATES[cat])
        carrier, flight, orig, dest, extra = _random_flight()
        text = template.format(carrier=carrier, flight=flight, orig=orig, dest=dest, extra=extra).strip()
        sentiment = SENTIMENT_MAP[cat]
        topic_labels = TOPIC_MAP.get(cat, {})
        row = {"text": text, "sentiment": sentiment, "carrier": carrier,
               "orig": orig, "dest": dest, "flight": flight}
        for t in TOPICS:
            row[t] = topic_labels.get(t, 0)
        rows.append(row)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate()
    print(df["sentiment"].value_counts())
    print(df[TOPICS].sum())
    df.to_csv("data/reviews.csv", index=False)
    print(f"Generated {len(df)} reviews → data/reviews.csv")
