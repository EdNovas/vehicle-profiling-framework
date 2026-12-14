"""Model-year ranges as a VLM writes them, for example '2018-2022' or '2019-present' (Section 2.7, supplement)."""
import re
from typing import NamedTuple

_YEAR = re.compile(r"((?:19|20)\d{2})(s?)")
_OPEN_END = re.compile(r"\b(present|current|now|ongoing|onwards?|newer|later)\b|\d{4}\s*\+")


class YearRange(NamedTuple):
    first: int
    last: int

    def up_to(self, newest):
        """The same range, ending at the model year `newest` at the latest."""
        return YearRange(min(self.first, newest), min(self.last, newest))

    def middle(self):
        """The model year in the middle, or the two middle years if the number of years is even."""
        return sorted({(self.first + self.last) // 2, (self.first + self.last + 1) // 2})


def parse_years(text, recording_year):
    """YearRange of texts such as '2018-2022', '2019-present', '2018' or '1990s', or None without a year.

    An open range ends at the year after the recording year, because vehicles of the next model year are already sold
    at that time, and no other range ends later than that. The recording year must be given. The date of today would
    change the result from one year to the next.
    """
    text = str(text or "").lower()
    years = []
    for year, decade in _YEAR.findall(text):
        years += [int(year), int(year) + 9] if decade else [int(year)]
    if not years:
        return None
    newest = recording_year + 1
    last = newest if _OPEN_END.search(text) else min(max(years), newest)
    return YearRange(min(years), max(min(years), last))
