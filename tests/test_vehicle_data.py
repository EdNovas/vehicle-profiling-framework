"""Model years, databases and emission factors. All values in the small tables are invented."""
import pytest

from vehicle_profiling.databases import VehicleDatabases
from vehicle_profiling.emissions import EmissionFactors, vehicle_class
from vehicle_profiling.years import YearRange, parse_years


# ------------------------------------------------------------------------------------------------------ model years
@pytest.mark.parametrize("text, expected", [
    ("2018-2022", (2018, 2022)), ("2018 to 2022", (2018, 2022)), ("2018", (2018, 2018)), ("1990s", (1990, 1999)),
    ("2019-present", (2019, 2027)), ("2019+", (2019, 2027)), ("2026-2030", (2026, 2027)),
    ("Unknown", None), ("", None), (None, None)])
def test_model_year_ranges(text, expected):
    assert parse_years(text, recording_year=2026) == expected


def test_an_open_range_depends_on_the_recording_year_only():
    assert parse_years("2019-present", recording_year=2021) == (2019, 2022)


def test_middle_of_a_range():
    assert YearRange(2018, 2022).middle() == [2020]
    assert YearRange(2018, 2021).middle() == [2019, 2020]
    assert YearRange(2018, 2027).up_to(2026) == (2018, 2026)


# -------------------------------------------------------------------------------------------------------- databases
EPA = """make,model,baseModel,year,VClass,fuelType1,atvType,eng_dscr,displ,comb08,co2TailpipeGpm
Honda,CR-V AWD,CR-V,2017,Small SUV,Regular Gasoline,,,1.5,29,300
Honda,CR-V AWD,CR-V,2020,Small SUV,Regular Gasoline,,,1.5,29,310
Honda,CR-V Hybrid AWD,CR-V,2020,Small SUV,Regular Gasoline,Hybrid,,2.0,38,230
Honda,CR-V AWD,CR-V,2023,Small SUV,Regular Gasoline,,,1.5,30,290
Ford,Bronco 4WD,Bronco,2021,Standard SUV,Regular Gasoline,,,2.3,20,450
Ford,Bronco Sport 4WD,Bronco Sport,2021,Small SUV,Regular Gasoline,,,1.5,26,340
Toyota,Prius,Prius,2018,Midsize Cars,Regular Gasoline,Hybrid,,1.8,52,170
Volkswagen,Jetta,Jetta,2012,Compact Cars,Regular Gasoline,,,2.5,26,340
Volkswagen,Jetta,Jetta,2012,Compact Cars,Diesel,Diesel,,2.0,34,300
Tesla,Model 3 Long Range,Model 3,2020,Midsize Cars,Electricity,EV,,,130,0
Dodge,Ram 1500 Pickup 4WD,Ram 1500 Pickup,2010,Standard Pickup Trucks,Regular Gasoline,,,5.7,15,590
"""
CVS = """MAKE,MODEL,MYR,OL,OW,"OH ",WB,"CW "
HONDA,CR-V LX 4DR SUV AWD,20,459,186,169,266,1500
HONDA,CR-V TOURING 4DR SUV AWD,20,459,186,169,266,1600
HONDA,CRV HYBRID 4DR SUV AWD,20,459,186,169,266,1700
FORD,BRONCO SPORT 4DR SUV,20,439,189,178,267,1560
"""
TESTS = """Model Year,Represented Test Veh Make,Represented Test Veh Model,Test Procedure Cd,Test Fuel Type Cd,\
THC (g/mi),CO (g/mi),NOx (g/mi)
2020,HONDA,CR-V AWD,21,61,0.01,0.1,0.004
2020,HONDA,CR-V AWD,21,61,0.02,0.2,0.006
2020,HONDA,CR-V AWD,21,61,0.05,0.5,0.020
2020,HONDA,CR-V AWD,3,61,9,9,9
2020,HONDA,CR-V AWD,21,38,9,9,9
"""


@pytest.fixture
def databases(tmp_path):
    for name, text in (("vehicles.csv", EPA), ("cvs/cvs_2020.csv", CVS), ("tests/testcar_2020.csv", TESTS)):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    return VehicleDatabases(tmp_path / "vehicles.csv", tmp_path / "cvs", tmp_path / "tests")


def test_rows_inside_the_range_with_the_conventional_powertrain(databases):
    found = databases.look_up("Honda", "CRV", YearRange(2017, 2022))
    assert found["powertrain"] == "gasoline" and found["epa_rows"] == 2
    assert found["co2_g_mi"] == 305 and found["curb_weight_kg"] == 1550 and found["wheelbase_cm"] == 266
    # Median of the three city tests with gasoline. The highway test and the test with E85 are left out.
    assert (found["cert_tests"], found["cert_nox_g_mi"], found["cert_hc_g_mi"]) == (3, 0.006, 0.02)


@pytest.mark.parametrize("model, badge", [("CR-V Hybrid", None), ("CR-V", "hybrid")])
def test_the_name_or_a_badge_shows_the_powertrain(databases, model, badge):
    found = databases.look_up("Honda", model, YearRange(2017, 2022), badge)
    assert (found["powertrain"], found["co2_g_mi"], found["curb_weight_kg"]) == ("hybrid", 230, 1700)


def test_similar_names_stay_apart(databases):
    years = YearRange(2021, 2021)
    assert databases.look_up("Ford", "Bronco", years)["co2_g_mi"] == 450
    assert databases.look_up("Ford", "Bronco Sport Badlands", years)["co2_g_mi"] == 340


def test_other_names_of_make_and_model(databases):
    assert databases.look_up("RAM", "1500", YearRange(2009, 2012))["co2_g_mi"] == 590
    assert databases.look_up("VW", "Jetta TDI", YearRange(2011, 2014))["co2_g_mi"] == 300


def test_models_with_one_powertrain(databases):
    assert databases.look_up("Toyota", "Prius", YearRange(2016, 2022))["powertrain"] == "hybrid"
    tesla = databases.look_up("Tesla", "Model 3", YearRange(2018, 2023))
    assert (tesla["powertrain"], tesla["co2_g_mi"], tesla["cert_nox_g_mi"]) == ("electric", 0, 0)


def test_no_matching_row(databases):
    assert databases.look_up("Honda", "CR-V", YearRange(1997, 2001)) == {"powertrain": "gasoline"}
    assert databases.look_up("Skoda", "Octavia", YearRange(2018, 2020)) == {"powertrain": "gasoline"}


# ------------------------------------------------------------------------------------------------- emission factors
FACTORS = """vehicle_class,model_year,fuel,NOx,CO2
Passenger car,1990,Gasoline,1.0,250
Passenger car,2018,Gasoline,0.04,200
Passenger car,2019,Gasoline,0.02,190
Passenger car,2020,Gasoline,0.01,180
Passenger car,1990,Diesel,2.0,240
Passenger car,2018,Diesel,0.20,170
Passenger car,2019,Diesel,0.15,165
Passenger car,2020,Diesel,0.10,160
"""
FLEET = """vehicle_class,model_year,fuel,count
Passenger car,1990,Gasoline,10
Passenger car,2020,Gasoline,60
Passenger car,2020,Diesel,10
Passenger car,2020,Electricity,20
"""


@pytest.fixture
def factor_files(tmp_path):
    (tmp_path / "factors.csv").write_text(FACTORS)
    (tmp_path / "fleet.csv").write_text(FLEET)
    return tmp_path


def test_type_average_over_the_registered_vehicles(factor_files):
    factors = EmissionFactors(factor_files / "factors.csv", factor_files / "fleet.csv")
    average = factors.of_type("passenger car")
    assert average["NOx"] == pytest.approx((10 * 1.0 + 60 * 0.01 + 10 * 0.10 + 20 * 0) / 100)
    assert average["CO2"] == pytest.approx((10 * 250 + 60 * 180 + 10 * 160 + 20 * 0) / 100)
    assert factors.of_type("passenger truck") is None


def test_factors_of_one_vehicle(factor_files):
    factors = EmissionFactors(factor_files / "factors.csv")

    def nox(fuel, first, last, year="middle"):
        return factors.of_vehicle("passenger car", fuel, YearRange(first, last), year)["NOx"]

    assert nox("gasoline", 2018, 2020) == 0.02
    assert nox("gasoline", 2018, 2019) == pytest.approx(0.03)        # mean of the two middle years
    assert (nox("gasoline", 2018, 2020, "first"), nox("gasoline", 2018, 2020, "last")) == (0.04, 0.01)
    assert nox("gasoline", 2018, 2027) == 0.02                       # the table ends in 2020
    assert nox("gasoline", 1975, 1980) == 1.0                        # older than the table
    assert nox("hybrid", 2020, 2020) == nox("plug-in hybrid", 2020, 2020) == 0.01
    assert nox("electric", 2020, 2020) == 0
    assert factors.of_vehicle("passenger truck", "gasoline", YearRange(2020, 2020)) is None


@pytest.mark.parametrize("name, expected", [
    ("Sedan", "passenger car"), ("sports_car", "passenger car"), ("Hatchback", "passenger car"),
    ("SUV", "passenger truck"), ("pickup_truck", "passenger truck"), ("work_van", "passenger truck"),
    ("Truck", None), ("bus", None), ("motorcycle", None), (None, None)])
def test_moves_class_of_a_vehicle_type(name, expected):
    assert vehicle_class(name) == expected


def test_a_missing_column_is_named(tmp_path):
    (tmp_path / "factors.csv").write_text("class,year,NOx\n")
    with pytest.raises(ValueError, match="vehicle_class"):
        EmissionFactors(tmp_path / "factors.csv")
