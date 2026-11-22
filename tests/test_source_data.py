import csv
from pathlib import Path
import unittest

DATA = Path(__file__).resolve().parents[1] / "data"

TABLES = {
    'connections': ('layout origin dest base_minutes access state', 'layout origin dest'),
    'services': ('exhibit area_base area_trial experience alternatives crowd_capacity spillover', 'exhibit'),
    'calendar': ('day layout exhibit area from_minute to_minute open_state activity', 'day exhibit from_minute'),
    'visits': ('visit day layout mobility people ended sample_set', 'visit'),
    'positions': ('ping visit member minute zone signal', 'ping'),
    'spotchecks': ('observation visit start end area reason spillover_confirmed', 'observation'),
    'plans': ('plan state robots_zone shared_room talk_zone observed_from observed_through', 'plan'),
    'rules': ('scope min_retained max_queue_minutes window_minutes', 'scope'),
}


class SourceDataTests(unittest.TestCase):
    def load(self, name):
        fields, _ = TABLES[name]
        with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as handle:
            contents = csv.DictReader(handle)
            self.assertEqual(contents.fieldnames, fields.split())
            records = list(contents)
        self.assertTrue(records)
        self.assertTrue(all(None not in row and None not in row.values() for row in records))
        return records

    def test_format_and_record_keys(self):
        for name, (_, key) in TABLES.items():
            with self.subTest(table=name):
                records = self.load(name)
                values = [tuple(row[field] for field in key.split()) for row in records]
                self.assertTrue(all(all(value) for value in values))
                self.assertEqual(len(values), len(set(values)))

    def test_related_source_records(self):
        rows = {name: self.load(name) for name in TABLES}
        visits = {r["visit"] for r in rows["visits"]}
        self.assertTrue(all(r["visit"] in visits for r in rows["positions"]))
        self.assertTrue(any(r["open_state"] == "closed" for r in rows["calendar"]))
        self.assertTrue(any(r["reason"] == "queue" for r in rows["spotchecks"]))
        self.assertTrue(any(r["access"] == "step_only" for r in rows["connections"]))
        self.assertEqual({"proposed", "trial"}, {r["state"] for r in rows["plans"]})

    def test_analysis_runtime(self):
        import numpy
        import scipy
        from sklearn.cluster import KMeans

        self.assertEqual(numpy.__version__, "2.2.6")
        self.assertEqual(scipy.__version__, "1.15.3")
        self.assertEqual(KMeans(n_clusters=2).n_clusters, 2)
