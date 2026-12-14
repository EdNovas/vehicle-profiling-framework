"""MOVES emission factors of a vehicle or of a vehicle type (Section 2.8 of the paper).

The user runs MOVES and gives the results as CSV files:

    factors   vehicle_class, model_year, fuel, NOx, CO, HC, CO2    running exhaust in g/km, one column per substance
    fleet     vehicle_class, model_year, fuel, count               registered vehicles of the region

vehicle_class is "passenger car" or "passenger truck". A hybrid gets the gasoline factor, because MOVES has no class for
hybrids. A vehicle without a combustion engine has no exhaust.
"""
import re

import pandas as pd

from .years import YearRange

KEYS = ["vehicle_class", "fuel", "model_year"]
MOVES_FUEL = {"hybrid": "gasoline", "plug-in hybrid": "gasoline"}
NO_EXHAUST = ("electric", "electricity", "hydrogen")

_PASSENGER_TRUCK = re.compile(r"\b(suv|sport utility|crossover|pick-?up|van|minivan)\b", re.I)
_PASSENGER_CAR = re.compile(r"\b(car|sedan|saloon|coupe|hatchback|wagon|convertible|cabriolet|roadster)\b", re.I)


def vehicle_class(vehicle_type):
    """MOVES class of a vehicle type, or None for buses, heavy trucks, motorcycles and unknown types."""
    text = str(vehicle_type or "").replace("_", " ")
    if _PASSENGER_TRUCK.search(text):
        return "passenger truck"
    return "passenger car" if _PASSENGER_CAR.search(text) else None


class EmissionFactors:
    def __init__(self, factors, fleet=None):
        """Paths of the CSV files. Without a fleet there are no type averages."""
        table = _read(factors, KEYS)
        self.substances = [column for column in table.columns if column not in KEYS]
        self._table = table.set_index(KEYS)[self.substances].astype(float).sort_index()
        if self._table.index.has_duplicates:
            raise ValueError(f"{factors}: more than one row for the same class, fuel and model year")
        self._newest = max(self._table.index.get_level_values("model_year"))
        self._type_average = self._average(fleet) if fleet else {}

    def of_vehicle(self, vehicle_class, fuel, years, year="middle"):
        """Factors of one vehicle, or None if the table does not hold its class and fuel.

        years: YearRange of the identified model. year: "middle", "first" or "last" year of this range.
        """
        if fuel in NO_EXHAUST:
            return dict.fromkeys(self.substances, 0.0)
        try:
            rows = self._table.loc[(vehicle_class, MOVES_FUEL.get(fuel, fuel))]
        except KeyError:
            return None
        years = years.up_to(self._newest)
        chosen = {"first": [years.first], "last": [years.last], "middle": years.middle()}[year]
        # A model year that is not in the table gets the factors of the nearest one, for example very old vehicles.
        nearest = [min(rows.index, key=lambda known: abs(known - wanted)) for wanted in chosen]
        return rows.loc[nearest].mean().to_dict()

    def of_type(self, vehicle_class):
        """Mean factors of the registered vehicles of this class, or None without a fleet."""
        return self._type_average.get(vehicle_class)

    def _average(self, fleet):
        """EF_t = sum(N EF) / sum(N) over the model years and fuels of the registered vehicles (Equation 8)."""
        vehicles = _read(fleet, [*KEYS, "count"])
        factors = [self.of_vehicle(name, fuel, YearRange(year, year))
                   for name, fuel, year in vehicles[KEYS].itertuples(index=False)]
        if None in factors:
            raise ValueError(f"{fleet}: it has a class or a fuel without emission factors")
        numbers, classes = vehicles["count"], vehicles["vehicle_class"]
        sums = pd.DataFrame(factors).mul(numbers, axis=0).groupby(classes).sum()
        return sums.div(numbers.groupby(classes).sum(), axis=0).to_dict("index")


def _read(path, columns):
    table = pd.read_csv(path)
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{path}: these columns are missing: {', '.join(missing)}")
    for column in ("vehicle_class", "fuel"):
        if column in table.columns:
            table[column] = table[column].str.strip().str.lower()
    return table
