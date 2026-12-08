"""The web page (docs/) shows the stored worst cases: its data files must match data/."""
import json

import pytest

from kkt_pep.data import load_records
from kkt_pep.web import SWEEPS, WEB_DATA, export_record


@pytest.mark.parametrize("sweep", SWEEPS)
def test_web_data_is_up_to_date(sweep):
    """If this fails, run `python -m kkt_pep.web` after changing data/."""
    text = (WEB_DATA / f"{sweep}.js").read_text()
    shown = json.loads(text[text.index("] = ") + 4:].strip().rstrip(";"))
    assert shown == [export_record(rec) for rec in load_records(sweep)]
