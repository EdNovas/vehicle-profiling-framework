"""Vehicle data from three government databases (Section 2.7 of the paper and the supplement on the databases).

    EPA fuel economy file                 vehicle class, fuel, engine size, fuel economy, tailpipe CO2 rating
    Canadian Vehicle Specifications       length, width, height, wheelbase, curb weight
    EPA test car list                     NOx, CO and HC of the certification tests

The user downloads the files (see the README). A vehicle gets the values of the rows whose make and model match the
answer of the VLM and whose model year lies inside the identified range. Written lists in data/model_names.yaml join
different names of one model and keep similar names of different models apart. If a model was sold with several
powertrains, the conventional one is assumed unless the model name or a badge shows another one, and only the rows
with this powertrain are used.
"""
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

GASOLINE, DIESEL, HYBRID, PLUG_IN, ELECTRIC, HYDROGEN, OTHER = (
    "gasoline", "diesel", "hybrid", "plug-in hybrid", "electric", "hydrogen", "other")
CONVENTIONAL_FIRST = (GASOLINE, HYBRID, DIESEL, ELECTRIC, PLUG_IN, HYDROGEN, OTHER)

# Words in a model name that show the powertrain.
POWERTRAIN_WORDS = {
    PLUG_IN: r"phev|plug-? ?in|\bprime\b|4xe|e-hybrid|\benergi\b|\bvolt\b|tfsi ?e\b|recharge|a3\b.*e-tron|cooper se\b",
    ELECTRIC: r"\b(ev|bev|electric|electrified|recharge|e-transit|e-?sprinter|500e)\b|\dev\b|e-tron|e-golf|cooper se\b",
    HYBRID: r"hybrid|\bf?hev\b",
    DIESEL: r"\b(tdi|diesel|duramax|cummins|cdi|crdi|td6)\b|bluetec|ecodiesel|power ?stroke",
}
# Letters after a model number, for example 330e, RX 450h and 328d. They count only if the model was sold with this
# powertrain in the years of the range, because a Mercedes-Benz 300 E of 1990 is not a plug-in hybrid.
POWERTRAIN_LETTERS = {PLUG_IN: r"\d\de\b", HYBRID: r"\d\dhl?\b", DIESEL: r"\d\dd\b"}

# EPA test car list: city driving cycle (test procedure codes) and fuels (test fuel codes).
CITY_TESTS = (2, 21, 25, 31, 35)
TEST_FUELS = {**{code: GASOLINE for code in (1, 6, 22, 23, 46, 47, 48, 49, 61)}, **{code: DIESEL for code in (9, 19)}}
CERTIFICATION = ["cert_nox_g_mi", "cert_co_g_mi", "cert_hc_g_mi"]
# Column names of the list since model year 2010, and of the files for model years 2000 to 2009.
TEST_COLUMNS = {
    "year": ("Model Year", "MDLYR_DT"), "make": ("Represented Test Veh Make", "VI_MFR_NM"),
    "model": ("Represented Test Veh Model", "CL_NM"), "procedure": ("Test Procedure Cd", "TST_PRC_CD"),
    "fuel": ("Test Fuel Type Cd", "VEH_FL_TYP_CD"), "cert_nox_g_mi": ("NOx (g/mi)", "CMYT_NOX_MSR"),
    "cert_co_g_mi": ("CO (g/mi)", "CMYT_CO_FE_MSR"), "cert_hc_g_mi": ("THC (g/mi)", "CMYT_HC_FE_MSR"),
}


def powertrains_named(text, patterns=(POWERTRAIN_WORDS, POWERTRAIN_LETTERS)):
    """Powertrains that a model name shows, the most specific one first."""
    return [p for group in patterns for p, words in group.items() if re.search(words, str(text), re.I)]


def choose_powertrain(available, name, badge=None):
    """The powertrain that the name or a badge shows, or else the most conventional one of the available ones."""
    badges = [badge] if badge else []
    for powertrain in powertrains_named(name) + badges:
        similar = {HYBRID: PLUG_IN, PLUG_IN: HYBRID}.get(powertrain)       # a 'Pacifica Hybrid' is a plug-in hybrid
        for candidate in (powertrain, similar):
            if candidate in available:
                return candidate
    shown = powertrains_named(name, [POWERTRAIN_WORDS]) + badges
    return shown[0] if shown else next((p for p in CONVENTIONAL_FIRST if p in available), GASOLINE)


# ---------------------------------------------------------------------------------------------------------- names
def plain(name):
    """Lower-case letters and digits only: 'CR-V' -> 'crv', 'F-150' -> 'f150'."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


class ModelNames:
    """Finds the models that a text stands for, whether it comes from the VLM or from one of the databases."""

    def __init__(self, base_models):
        """base_models: (make, base model) pairs of the EPA file."""
        lists = yaml.safe_load((Path(__file__).parent / "data" / "model_names.yaml").read_text(encoding="utf-8"))
        self.makes, self.related, self.test_car_makes = lists["makes"], lists["related_makes"], lists["test_car_makes"]
        self.too_heavy = re.compile(lists["too_heavy"])
        self.rewrite = {make: [(re.compile(p), r) for p, r in rules] for make, rules in lists["rewrite"].items()}
        self.known = defaultdict(dict)                     # make -> plain name -> models it stands for
        self._found = {}
        for make, base in base_models:
            for name in str(base).split("/"):
                name = re.sub(r" (pickup|cargo van|cargo|passenger|coupe|roadster)$", "", name.strip(), flags=re.I)
                self._add(self.make(make), name, name)
        for make, names in lists["models"].items():
            for name in names:
                self._add(make, name, name)
        for make, names in lists["same_model"].items():
            for name, models in names.items():
                self._add(make, name, models)
        self.includes, self.otherwise = (
            {(make, plain(name)): self._models_of(make, models)
             for make, names in lists[section].items() for name, models in names.items()}
            for section in ("includes", "otherwise"))

    def _add(self, make, name, models):
        self.known[make][plain(name)] = self._models_of(make, models)

    @staticmethod
    def _models_of(make, models):
        """((make, model), ...) of one entry of the lists. 'ram:1500' is a model of another make."""
        models = models if isinstance(models, list) else [models]
        return tuple((mk or make, plain(model)) for mk, _, model in (str(m).rpartition(":") for m in models))

    def make(self, text):
        name = " ".join(str(text).lower().split())
        return self.makes.get(name, name)

    def models(self, make, text):
        """((make, model), ...) of a make and a model text, for example ('honda', 'crv') for 'CR-V EX-L'."""
        if (make, text) not in self._found:
            self._found[make, text] = self._models(self.make(make), str(text))
        return self._found[make, text]

    def _models(self, make, text):
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()             # Protegé -> Protege
        text = " ".join(text.lower().replace("&", " and ").replace("(", " (").split())
        if self.too_heavy.search(text):
            return ()
        text = re.sub(rf"^(new (?!yorker))?({re.escape(make)} )?(?=\S)", "", text)
        for pattern, replacement in self.rewrite.get(make, ()):
            text = pattern.sub(replacement, text)
        whole = self._longest_name(make, text)
        if whole or "/" not in text:
            return whole
        return tuple(dict.fromkeys(m for part in text.split("/") for m in self._longest_name(make, part)))

    def _longest_name(self, make, text):
        """The longest known name at the start of the text. Words are compared whole: CX-3 is not CX-30."""
        known = self.known.get(make, {})
        for between_words in (r"\s+", r"[\s-]+"):
            words = re.split(between_words, text.strip())
            for n in range(min(len(words), 5), 0, -1):
                if plain("".join(words[:n])) in known:
                    return known[plain("".join(words[:n]))]
        number = re.match(r"([a-z]*\d+)[a-z]{1,2}\b", text)             # a letter after the number: G37x, A8L
        return known.get(number.group(1), ()) if number else ()


# ------------------------------------------------------------------------------------------------------ databases
class _Table:
    """Rows of one database with an index by model."""

    def __init__(self, rows, models):
        self.rows = rows.reset_index(drop=True)
        self.index = defaultdict(list)
        for number, found in enumerate(models):
            for model in found:
                self.index[model].append(number)

    def find(self, models, years):
        """Rows of these models with a model year inside the range."""
        rows = self.rows.loc[sorted({n for model in models for n in self.index.get(model, ())})]
        return rows[rows["year"].between(years.first, years.last)]


class VehicleDatabases:
    def __init__(self, epa_fuel_economy, cvs_folder=None, epa_test_cars=None):
        """Paths of the EPA file vehicles.csv, of the folder with the Canadian files and of the folder with the EPA
        test car files. The last two are optional."""
        epa = _read_epa(epa_fuel_economy)
        self.names = ModelNames(epa[["make", "base"]].drop_duplicates().itertuples(index=False, name=None))
        rows = zip(epa["make"], epa["model"], epa["base"])
        self.epa = _Table(epa, [self.names.models(mk, m) or self.names.models(mk, base) for mk, m, base in rows])
        self.cvs = self.test_cars = None
        if cvs_folder:
            cvs = _read_cvs(cvs_folder)
            self.cvs = _Table(cvs, [self.names.models(mk, m) for mk, m in zip(cvs["make"], cvs["model"])])
        if epa_test_cars:
            tests = _read_test_cars(epa_test_cars)
            rows = zip(tests["make"], tests["model"])
            self.test_cars = _Table(tests, [self._test_car_models(mk, m) for mk, m in rows])

    def _test_car_models(self, manufacturer, model):
        makes = self.names.test_car_makes.get(str(manufacturer).strip().lower(), [manufacturer])
        return dict.fromkeys(found for make in makes for found in self.names.models(make, model))

    def _rows(self, table, make, model, years):
        make = self.names.make(make)
        for name in (make, *self.names.related.get(make, ())):
            models = self.names.models(name, model)
            for choice in ([m for own in models for m in (own, *self.names.includes.get(own, ()))],
                           [m for own in models for m in self.names.otherwise.get(own, ())]):
                rows = table.find(choice, years)
                if len(rows):
                    return rows
        return rows

    def look_up(self, make, model, years, badge=None):
        """All values that the databases hold for a vehicle. Values without a matching row are left out.

        badge: "hybrid" or "diesel" if a badge on the vehicle shows this powertrain.
        """
        epa = self._rows(self.epa, make, model, years)
        powertrain = choose_powertrain(set(epa["powertrain"]), model, badge)
        result = {"powertrain": powertrain}
        rows = epa[epa["powertrain"] == powertrain]
        if len(rows):
            result.update(epa_class=rows["vehicle_class"].mode()[0], epa_fuel=rows["fuel"].mode()[0],
                          epa_rows=len(rows), **_means(rows, ["engine_l", "mpg_combined", "co2_g_mi"]))
        if self.cvs:
            rows = _with_powertrain(self._rows(self.cvs, make, model, years), powertrain)
            if len(rows):
                result.update(cvs_rows=len(rows), **_means(rows, list(_CVS_VALUES.values())))
        if self.test_cars and powertrain in (ELECTRIC, HYDROGEN):
            result.update(dict.fromkeys(CERTIFICATION, 0.0))                       # no exhaust
        elif self.test_cars:
            rows = self._rows(self.test_cars, make, model, years)
            rows = rows[rows["fuel"] == (DIESEL if powertrain == DIESEL else GASOLINE)]
            rows = _with_powertrain(rows, powertrain)
            if len(rows):
                result.update(cert_tests=len(rows), **rows[CERTIFICATION].median().round(5).dropna().to_dict())
        return result


def _with_powertrain(rows, powertrain):
    """The rows whose model name shows the powertrain, or else the rows that show none, or else all rows.

    The Canadian file and the test car list have no column for the powertrain, only words in the model name.
    """
    named = [powertrains_named(model) for model in rows["model"]]
    choices = [[powertrain in p and not (powertrain == HYBRID and PLUG_IN in p) for p in named], [not p for p in named]]
    if powertrain == PLUG_IN:                              # 'PACIFICA HYBRID'
        choices.insert(1, [HYBRID in p for p in named])
    return next((rows[chosen] for chosen in choices if any(chosen)), rows)


def _means(rows, columns):
    return {c: round(float(rows[c].mean()), 3) for c in columns if rows[c].notna().any()}


# ---------------------------------------------------------------------------------------------------------- files
def _read_epa(path):
    columns = {"make": "make", "model": "model", "baseModel": "base", "year": "year", "VClass": "vehicle_class",
               "fuelType1": "fuel", "atvType": "technology", "eng_dscr": "engine_text", "displ": "engine_l",
               "comb08": "mpg_combined", "co2TailpipeGpm": "co2_g_mi"}
    rows = pd.read_csv(path, usecols=list(columns), low_memory=False).rename(columns=columns)
    text = rows[["model", "engine_text"]].fillna("").agg(" ".join, axis=1)
    rows["powertrain"] = [_epa_powertrain(*values) for values in zip(rows["technology"], rows["fuel"], text)]
    rows["co2_g_mi"] = rows["co2_g_mi"].where(rows["co2_g_mi"] >= 0)            # -1 stands for a missing value
    return rows


def _epa_powertrain(technology, fuel, text):
    mild_hybrid = re.search(r"Mild|eTorque|eAssist|MHEV", text)                # these count as conventional
    if technology == "Plug-in Hybrid":
        return PLUG_IN
    if technology == "Hybrid" and not mild_hybrid:
        return HYBRID
    for word, powertrain in (("Electricity", ELECTRIC), ("Hydrogen", HYDROGEN), ("Diesel", DIESEL),
                             ("Gasoline", GASOLINE)):
        if word in str(fuel):
            return powertrain
    return OTHER


PLAUSIBLE_WEIGHT_KG = (600, 4200)
_CVS_VALUES = {"OL": "length_cm", "OW": "width_cm", "OH": "height_cm", "WB": "wheelbase_cm", "CW": "curb_weight_kg"}


def _read_cvs(folder):
    """The yearly CSV files. The model year is the number with four digits in the file name."""
    tables = []
    for path in sorted(Path(folder).glob("*.csv")):
        year = re.search(r"(19|20)\d\d", path.name)
        if not year:
            raise ValueError(f"{path.name}: the file name of a Canadian file must hold its model year")
        table = pd.read_csv(path, encoding="latin-1").rename(columns=str.strip)
        tables.append(table.rename(columns={"MAKE": "make", "MODEL": "model", **_CVS_VALUES}).assign(year=int(year[0])))
    if not tables:
        raise FileNotFoundError(f"no CSV files in {folder}")
    rows = pd.concat(tables, ignore_index=True)[["make", "model", "year", *_CVS_VALUES.values()]]
    for column in _CVS_VALUES.values():
        rows[column] = pd.to_numeric(rows[column].astype(str).str.replace(",", ""), errors="coerce")
    weight = rows["curb_weight_kg"]                                  # a few rows hold a typing error or pounds
    rows["curb_weight_kg"] = weight.where(weight.between(*PLAUSIBLE_WEIGHT_KG))
    return rows


def _read_test_cars(folder):
    """City driving cycle tests with gasoline or diesel from the yearly files (CSV or XLSX, model year 2000 on)."""
    tables = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() == ".csv":
            table = pd.read_csv(path, encoding="latin-1", low_memory=False)
        elif path.suffix.lower() == ".xlsx":
            table = pd.read_excel(path)
        else:
            continue
        names = {old: new for new, choices in TEST_COLUMNS.items() for old in choices if old in table.columns}
        if len(names) != len(TEST_COLUMNS):
            raise ValueError(f"{path.name}: not a test car file of model year 2000 or later")
        tables.append(table[list(names)].rename(columns=names))
    if not tables:
        raise FileNotFoundError(f"no test car files in {folder}")
    rows = pd.concat(tables, ignore_index=True)
    for column in ("year", "procedure", "fuel", *CERTIFICATION):
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows["fuel"] = rows["fuel"].map(TEST_FUELS)
    return rows[rows["procedure"].isin(CITY_TESTS) & rows["fuel"].notna() & rows["year"].notna()]
