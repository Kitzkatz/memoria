"""Addleshaw-style Change of Control lexical retrieval profile."""

PROFILE = {
    "name": "change_of_control",
    "description": "Ordered legal phrase expansion for change-of-control provisions.",
    "weighted_phrases": [
        {"phrase": "change control", "proximity": 5, "boost": 5},
        {"phrase": "control changed", "proximity": 5, "boost": 5},
        {"phrase": "merger consolidation", "proximity": 10, "boost": 2},
        {"phrase": "sale transfer", "proximity": 10, "boost": 2},
        {"phrase": "change ownership", "proximity": 10, "boost": 2},
        {"phrase": "sale substantially", "proximity": 10, "boost": 2},
        {"phrase": "assets substantially", "proximity": 10, "boost": 2},
        {"phrase": "assignment transfer", "proximity": 10, "boost": 2},
        {"phrase": "sale assets", "proximity": 10, "boost": 2},
        {"phrase": "sale merger", "proximity": 10, "boost": 2},
        {"phrase": "transfer interest", "proximity": 10, "boost": 2},
        {"phrase": "business transfer", "proximity": 10, "boost": 2},
        {"phrase": "ownership transfer", "proximity": 10, "boost": 2},
        {"phrase": "transfer assign", "proximity": 10, "boost": 2},
        {"phrase": "management change", "proximity": 10, "boost": 2},
        {"phrase": "written notice", "proximity": 5, "boost": 1},
        {"phrase": "written consent", "proximity": 5, "boost": 1},
    ],
}
