"""Synthetic names built from fixed word lists.

Names are combinations of generic words and common given names and surnames. They do not
describe real organisations or people, and no external service is used.
"""

import numpy as np

VENDOR_NAME_PREFIXES: tuple[str, ...] = (
    "Apex", "Aravali", "Bluewater", "Brightline", "Cauvery", "Coastal", "Crescent",
    "Deccan", "Everest", "Ganga", "Golden", "Greenfield", "Himalaya", "Horizon", "Indus",
    "Konkan", "Lotus", "Malabar", "Meridian", "Narmada", "Nilgiri", "Northstar", "Orchid",
    "Pinnacle", "Sahyadri", "Silverline", "Summit", "Sunrise", "Vindhya", "Zenith",
)  # fmt: skip

VENDOR_NAME_INDUSTRIES: tuple[str, ...] = (
    "Agro", "Auto Components", "Cables", "Chemicals", "Construction", "Electricals",
    "Electronics", "Engineering", "Facility Services", "Fasteners", "Freight", "Hardware",
    "Infotech", "Logistics", "Machinery", "Metals", "Office Supplies", "Packaging",
    "Paints", "Pharma", "Plastics", "Polymers", "Power Systems", "Printing", "Safety Gear",
    "Software", "Steel", "Textiles", "Tools", "Travel",
)  # fmt: skip

VENDOR_NAME_SUFFIXES: tuple[str, ...] = (
    "Pvt Ltd", "Ltd", "LLP", "Enterprises", "Traders", "Industries", "Solutions",
    "& Co",
)  # fmt: skip

EMPLOYEE_GIVEN_NAMES: tuple[str, ...] = (
    "Aarav", "Aditi", "Akash", "Ananya", "Arjun", "Divya", "Farhan", "Gaurav", "Ishaan",
    "Jaya", "Karan", "Kavya", "Lakshmi", "Manish", "Meera", "Neha", "Nikhil", "Pooja",
    "Pranav", "Priya", "Rahul", "Rajesh", "Riya", "Rohan", "Sanjay", "Sara", "Shreya",
    "Siddharth", "Sneha", "Suresh", "Tanvi", "Uday", "Varun", "Vikram", "Zoya",
)  # fmt: skip

EMPLOYEE_SURNAMES: tuple[str, ...] = (
    "Agarwal", "Bhat", "Chatterjee", "Das", "Desai", "Fernandes", "Ghosh", "Gupta", "Iyer",
    "Jain", "Joshi", "Kapoor", "Khan", "Kulkarni", "Kumar", "Menon", "Mishra", "Nair",
    "Pandey", "Patel", "Pillai", "Rao", "Reddy", "Saxena", "Shah", "Sharma", "Singh",
    "Sinha", "Thomas", "Verma",
)  # fmt: skip


def _unique_combinations(
    rng: np.random.Generator, word_lists: tuple[tuple[str, ...], ...], count: int
) -> list[str]:
    capacity = 1
    for words in word_lists:
        capacity *= len(words)
    if count > capacity:
        raise ValueError(f"cannot generate {count} unique names; only {capacity} are possible")

    flat_indices = rng.choice(capacity, size=count, replace=False)
    word_indices = np.unravel_index(flat_indices, tuple(len(words) for words in word_lists))
    return [
        " ".join(words[int(index)] for words, index in zip(word_lists, indices, strict=True))
        for indices in zip(*word_indices, strict=True)
    ]


def generate_vendor_names(rng: np.random.Generator, count: int) -> list[str]:
    """Return ``count`` distinct vendor names, e.g. ``"Deccan Packaging Traders"``."""
    word_lists = (VENDOR_NAME_PREFIXES, VENDOR_NAME_INDUSTRIES, VENDOR_NAME_SUFFIXES)
    return _unique_combinations(rng, word_lists, count)


def generate_employee_names(rng: np.random.Generator, count: int) -> list[str]:
    """Return ``count`` distinct employee names, e.g. ``"Meera Kulkarni"``."""
    return _unique_combinations(rng, (EMPLOYEE_GIVEN_NAMES, EMPLOYEE_SURNAMES), count)
