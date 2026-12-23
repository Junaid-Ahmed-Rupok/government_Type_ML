"""The data contract: class labels, features, valid ranges and feature groups.

Every other module imports these names instead of hard-coding columns, so a
change to the dataset is made here and nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass

TARGET = "government_type"

#: Class order is part of the model contract. Never reorder without retraining.
CLASSES: tuple[str, ...] = (
    "Autocracy",
    "Democracy",
    "Hybrid",
    "Military",
    "Monarchy",
    "Communist",
    "Theocracy",
)

#: Ordered from most to least free, so the integer code is meaningful to a tree.
FREEDOM_LEVELS: tuple[str, ...] = ("Free", "Partly Free", "Not Free")


@dataclass(frozen=True)
class Feature:
    """One model input and the range it may take."""

    name: str
    label: str
    group: str
    low: float
    high: float
    choices: tuple[str, ...] = ()

    @property
    def is_categorical(self) -> bool:
        return bool(self.choices)


_REGIME = "Political rights & regime indices"
_GOVERNANCE = "Governance quality"
_ECONOMY = "Economy & trade"
_SOCIETY = "Human development"
_SECURITY = "Security & conflict"
_ENVIRONMENT = "Demography, innovation & environment"

GROUPS: tuple[str, ...] = (_REGIME, _GOVERNANCE, _ECONOMY, _SOCIETY, _SECURITY, _ENVIRONMENT)

_F = Feature
FEATURES: tuple[Feature, ...] = (
    _F("political_rights_score", "Political rights (1 = most free)", _REGIME, 1, 7),
    _F("civil_liberties_score", "Civil liberties (1 = most free)", _REGIME, 1, 7),
    _F("freedom_status", "Freedom status", _REGIME, 0, 2, FREEDOM_LEVELS),
    _F("democracy_score", "Democracy score", _REGIME, -10, 10),
    _F("electoral_process_score", "Electoral process", _REGIME, 0, 12),
    _F("press_freedom_score", "Press restriction (0 = most free)", _REGIME, 0, 100),
    _F("voice_accountability", "Voice & accountability", _REGIME, 0, 100),
    _F("corruption_perception_index", "Corruption perception (100 = clean)", _GOVERNANCE, 0, 100),
    _F("rule_of_law_index", "Rule of law", _GOVERNANCE, 0, 100),
    _F("government_effectiveness", "Government effectiveness", _GOVERNANCE, 0, 100),
    _F("regulatory_quality", "Regulatory quality", _GOVERNANCE, 0, 100),
    _F("political_stability", "Political stability", _GOVERNANCE, 0, 100),
    _F("gdp_per_capita_usd", "GDP per capita (USD)", _ECONOMY, 0, 250_000),
    _F("economic_freedom_index", "Economic freedom", _ECONOMY, 0, 100),
    _F("unemployment_rate", "Unemployment (%)", _ECONOMY, 0, 100),
    _F("inflation_rate", "Inflation (%)", _ECONOMY, -50, 1000),
    _F("trade_openness_index", "Trade openness (% of GDP)", _ECONOMY, 0, 500),
    _F("fdi_inflows_pct_gdp", "FDI inflows (% of GDP)", _ECONOMY, -100, 100),
    _F("foreign_aid_received_pct_gdp", "Foreign aid received (% of GDP)", _ECONOMY, 0, 100),
    _F("human_development_index", "Human development index", _SOCIETY, 0, 1),
    _F("literacy_rate", "Literacy (%)", _SOCIETY, 0, 100),
    _F("life_expectancy", "Life expectancy (years)", _SOCIETY, 20, 100),
    _F("gender_equality_index", "Gender equality index", _SOCIETY, 0, 1),
    _F("internet_penetration_rate", "Internet penetration (%)", _SOCIETY, 0, 100),
    _F("mobile_subscriptions_per_100", "Mobile subscriptions per 100", _SOCIETY, 0, 400),
    _F("infrastructure_quality_index", "Infrastructure quality", _SOCIETY, 0, 100),
    _F("education_expenditure_pct_gdp", "Education spending (% of GDP)", _SOCIETY, 0, 100),
    _F("military_expenditure_pct_gdp", "Military spending (% of GDP)", _SECURITY, 0, 100),
    _F("internal_conflict_index", "Internal conflict (10 = severe)", _SECURITY, 1, 10),
    _F("terrorism_impact_index", "Terrorism impact (10 = severe)", _SECURITY, 1, 10),
    _F("population_millions", "Population (millions)", _ENVIRONMENT, 0, 2000),
    _F("urban_population_percentage", "Urban population (%)", _ENVIRONMENT, 0, 100),
    _F("region_code", "Region code", _ENVIRONMENT, 1, 7),
    _F("research_development_pct_gdp", "R&D spending (% of GDP)", _ENVIRONMENT, 0, 100),
    _F("innovation_index", "Innovation index", _ENVIRONMENT, 0, 100),
    _F("environmental_performance_index", "Environmental performance", _ENVIRONMENT, 0, 100),
    _F("co2_emissions_per_capita", "CO2 per capita (tonnes)", _ENVIRONMENT, 0, 100),
    _F("renewable_energy_percentage", "Renewable energy (%)", _ENVIRONMENT, 0, 100),
)

BY_NAME: dict[str, Feature] = {f.name: f for f in FEATURES}
FEATURE_NAMES: tuple[str, ...] = tuple(BY_NAME)


def features_in_group(group: str) -> list[str]:
    """Return the feature names that belong to ``group``."""
    return [f.name for f in FEATURES if f.group == group]
