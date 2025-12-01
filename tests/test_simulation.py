import random
import unittest

from main import World


class SimulationTests(unittest.TestCase):
    def setUp(self) -> None:
        random.seed(42)

    def test_rain_increases_water(self) -> None:
        world = World(12, 8)
        world.weather_state = "rain"
        world.atmosphere_moisture = 80.0
        world.rain_scale = 1.0
        before = world.total_liquid_water()
        world._rainfall_step()
        after = world.total_liquid_water()
        self.assertGreater(after, before)

    def test_groundwater_recharge_adds_water(self) -> None:
        world = World(6, 6)
        cell = world.cells[0][0]
        cell.height = 0.3
        cell.water = 0.0
        world._groundwater_recharge()
        self.assertGreater(cell.water, 0.0)

    def test_shade_reduces_local_sunlight(self) -> None:
        world = World(5, 5)
        tree_idx = next(
            (i for i, pt in enumerate(world.plant_types) if pt.name == "Tree"),
            None,
        )
        self.assertIsNotNone(tree_idx, "Tree plant type should exist")
        center = world.cells[2][2]
        center.plant_stage = 2
        center.plant_type = tree_idx
        world.day_phase = 0.25  # ensure sunlight is non-zero
        shaded = world.sunlight_level() * world._shade_multiplier(2, 1)
        direct = world.sunlight_level()
        self.assertLess(shaded, direct)


if __name__ == "__main__":
    unittest.main()
