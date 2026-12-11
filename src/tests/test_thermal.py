import unittest
from thermal import ThermalGuard


class TestThermalGuard(unittest.TestCase):
    def test_stays_running_below_limit(self):
        g = ThermalGuard(pause_at=80, resume_at=70, min_pause=300)
        for t, temp in enumerate([55, 65, 75, 79.9]):
            self.assertIsNone(g.update(temp, [], t))
        self.assertFalse(g.paused)

    def test_pauses_at_limit(self):
        g = ThermalGuard(pause_at=80, resume_at=70, min_pause=300)
        self.assertEqual(g.update(81.8, [], 0), "pause")
        self.assertTrue(g.paused)
        self.assertIn("81.8", g.reason)
        self.assertIsNone(g.update(82.0, [], 1))  # no repeated pause event
        self.assertEqual(g.status()["peak_c"], 82.0)

    def test_pauses_when_the_pi_throttles(self):
        g = ThermalGuard()
        self.assertEqual(g.update(72.0, ["soft temperature limit"], 0), "pause")

    def test_under_voltage_alone_does_not_pause(self):
        g = ThermalGuard()
        self.assertIsNone(g.update(60.0, ["under-voltage"], 0))

    def test_hysteresis_and_min_pause(self):
        g = ThermalGuard(pause_at=80, resume_at=70, min_pause=300)
        g.update(81.0, [], 0)
        self.assertIsNone(g.update(75.0, [], 400))  # cooler, but not below resume_at
        self.assertIsNone(g.update(65.0, [], 100))  # below resume_at, but the minimum pause is not over
        self.assertEqual(g.update(65.0, [], 300), "resume")
        self.assertFalse(g.paused)

    def test_unknown_temperature_never_pauses_or_resumes(self):
        g = ThermalGuard(min_pause=0)
        self.assertIsNone(g.update(None, None, 0))
        g.update(85.0, [], 1)
        self.assertIsNone(g.update(None, None, 10))
        self.assertTrue(g.paused)

    def test_resume_must_be_below_pause(self):
        with self.assertRaises(ValueError):
            ThermalGuard(pause_at=70, resume_at=70)


if __name__ == "__main__":
    unittest.main()
