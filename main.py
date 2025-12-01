import json
import math
import random
import tkinter as tk
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# --- Simulation core -------------------------------------------------------


@dataclass
class CellState:
    height: float
    water: float = 0.0
    plant_stage: int = 0  # 0: empty, 1: sprout, 2: mature
    plant_type: Optional[int] = None
    health: float = 0.0
    age: int = 0
    seed_bank: Dict[int, int] = field(default_factory=dict)
    fertility: float = 0.5
    dead_matter: float = 0.0
    mycelium: float = 0.0
    fallen_tree_dir: Optional[Tuple[int, int]] = None
    fruits: int = 0


@dataclass
class Herbivore:
    x: int
    y: int
    energy: float = 1.0
    stomach: Dict[int, int] = field(default_factory=dict)  # plant_type -> seeds


@dataclass
class RLHerbivore:
    x: int
    y: int
    energy: float = 1.0
    hydration: float = 1.0
    sleep: float = 1.0  # 0-1
    stomach: Dict[int, int] = field(default_factory=dict)
    heading: Tuple[int, int] = (1, 0)
    genes: List[float] = field(default_factory=list)
    epsilon: float = 0.1
    alpha: float = 0.2
    gamma: float = 0.9
    hidden1_size: int = 64
    hidden2_size: int = 64
    w1: List[List[float]] = field(default_factory=list)  # [h1][input]
    b1: List[float] = field(default_factory=list)
    w2: List[List[float]] = field(default_factory=list)  # [h2][h1]
    b2: List[float] = field(default_factory=list)
    w3: List[List[float]] = field(default_factory=list)  # [actions][h2]
    b3: List[float] = field(default_factory=list)


@dataclass
class PlantType:
    name: str
    sprout_threshold: float
    moisture_need: float
    sunlight_need: float  # 0-1 daily light fraction
    spread_chance: float
    seed_burst_chance: float
    mature_age: int
    max_age: int
    stress_decay: float
    recover_rate: float
    color_sprout: str
    color_mature: str
    shade_strength: float = 0.0  # 0-1, how much light it blocks when mature
    fruiting: bool = False
    fruit_threshold: float = 0.0
    fruit_yield: int = 0


class World:
    """Grid-based ecosystem simulation with simple water flow and plant growth."""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.rain_scale = 0.2  # Scales rainfall release during storms.
        self.flow_rate = 0.25
        self.evap_rate = 0.003
        self.moisture_need = 0.01
        self.sprout_threshold = 0.05
        self.seed_spread_chance = 0.002
        self.global_temp = 16.0
        self.base_temp = 16.0
        self.temp_trend = 0.0
        self.temp_volatility = 0.12
        self.temp_damping = 0.02
        self.temp_base_drift = 0.002
        self.atmosphere_moisture = 2.0
        self.weather_state = "clear"  # clear, cloudy, rain
        self.weather_timer = 0
        self.tick_count = 0
        self.initial_water_patches = 12
        self.day_phase = random.random()
        self.season_phase = random.random()
        self.day_speed = 0.02
        self.season_speed = 0.002
        self.day_temp_amp = 4.0
        self.season_temp_amp = 6.0
        self.plant_types: List[PlantType] = [
            PlantType("Grass", sprout_threshold=0.04, moisture_need=0.01, sunlight_need=0.28, spread_chance=0.0035, seed_burst_chance=0.01, mature_age=40, max_age=240, stress_decay=0.02, recover_rate=0.01, shade_strength=0.0, color_sprout="#9ccc65", color_mature="#689f38"),
            PlantType("Shrub", sprout_threshold=0.06, moisture_need=0.015, sunlight_need=0.33, spread_chance=0.002, seed_burst_chance=0.012, mature_age=60, max_age=280, stress_decay=0.018, recover_rate=0.009, shade_strength=0.1, color_sprout="#81c784", color_mature="#388e3c"),
            PlantType("Fern", sprout_threshold=0.05, moisture_need=0.02, sunlight_need=0.12, spread_chance=0.0025, seed_burst_chance=0.014, mature_age=50, max_age=260, stress_decay=0.017, recover_rate=0.012, shade_strength=0.05, color_sprout="#a5d6a7", color_mature="#2e7d32"),
            PlantType("Succulent", sprout_threshold=0.03, moisture_need=0.006, sunlight_need=0.5, spread_chance=0.0015, seed_burst_chance=0.008, mature_age=70, max_age=320, stress_decay=0.015, recover_rate=0.008, shade_strength=0.0, color_sprout="#c5e1a5", color_mature="#7cb342"),
            PlantType("Tree", sprout_threshold=0.07, moisture_need=0.02, sunlight_need=0.35, spread_chance=0.0012, seed_burst_chance=0.006, mature_age=220, max_age=1400, stress_decay=0.006, recover_rate=0.006, shade_strength=0.8, color_sprout="#d0f0c0", color_mature="#1f3a24"),
            PlantType("Berry", sprout_threshold=0.05, moisture_need=0.018, sunlight_need=0.3, spread_chance=0.002, seed_burst_chance=0.006, mature_age=90, max_age=420, stress_decay=0.016, recover_rate=0.01, shade_strength=0.05, color_sprout="#f48fb1", color_mature="#d81b60", fruiting=True, fruit_threshold=0.6, fruit_yield=3),
        ]
        self.cells: List[List[CellState]] = [
            [CellState(self._base_height(x, y)) for x in range(width)]
            for y in range(height)
        ]
        self._smooth_height(iterations=3)
        self._seed_water()
        self._seed_plants()
        self.herbivores: List[Herbivore] = []  # Deprecated non-RL; kept empty.
        self.rl_agents: List[RLHerbivore] = []
        self._seed_rl_agents()
        self.predators: List[RLHerbivore] = []
        self._seed_predators()
        self.rl_losses: List[float] = []
        self.sound_map = [[0.0 for _ in range(self.width)] for _ in range(self.height)]
        self.scent_map = [[0.0 for _ in range(self.width)] for _ in range(self.height)]

    def _base_height(self, x: int, y: int) -> float:
        # Start with simple noise that is a bit lower near the edges.
        jitter = random.random() * 0.4
        edge_factor = min(
            x / self.width,
            y / self.height,
            1 - x / self.width,
            1 - y / self.height,
        )
        return 0.3 + jitter + edge_factor * 0.5

    def _smooth_height(self, iterations: int = 2) -> None:
        for _ in range(iterations):
            new_heights = [[0.0] * self.width for _ in range(self.height)]
            for y in range(self.height):
                for x in range(self.width):
                    total = 0.0
                    count = 0
                    for nx, ny in self._neighbors(x, y, include_self=True):
                        total += self.cells[ny][nx].height
                        count += 1
                    new_heights[y][x] = total / count if count else self.cells[y][x].height
            for y in range(self.height):
                for x in range(self.width):
                    self.cells[y][x].height = new_heights[y][x]

    def _seed_water(self) -> None:
        """Scatter initial ponds/lakes at low-elevation spots."""
        candidates = [
            (self.cells[y][x].height, x, y) for y in range(self.height) for x in range(self.width)
        ]
        candidates.sort(key=lambda item: item[0])  # lowest elevations first
        chosen = candidates[: max(1, self.initial_water_patches * 4)]
        random.shuffle(chosen)
        for _ in range(self.initial_water_patches):
            if not chosen:
                break
            _, cx, cy = chosen.pop()
            radius = random.randint(2, 4)
            depth = random.uniform(0.05, 0.18)
            for y in range(max(0, cy - radius), min(self.height, cy + radius + 1)):
                for x in range(max(0, cx - radius), min(self.width, cx + radius + 1)):
                    dist = abs(x - cx) + abs(y - cy)
                    if dist <= radius:
                        falloff = max(0.2, 1 - dist / (radius + 0.1))
                        self.cells[y][x].water += depth * falloff

    def _seed_plants(self, attempts: int = 350) -> None:
        """Randomly drop plant seeds of different types, loosely moisture-biased."""
        for _ in range(attempts):
            x = random.randrange(self.width)
            y = random.randrange(self.height)
            cell = self.cells[y][x]
            ptype = random.randrange(len(self.plant_types))
            traits = self.plant_types[ptype]
            moist_ok = cell.water > traits.sprout_threshold
            random_ok = random.random() < 0.2
            if moist_ok or random_ok:
                cell.plant_stage = 1
                cell.plant_type = ptype
                cell.health = 0.7
                cell.age = 0
                cell.fruits = 0

    def _seed_rl_agents(self, count: int = 2) -> None:
        for _ in range(count):
            x = random.randrange(self.width)
            y = random.randrange(self.height)
            agent = RLHerbivore(x, y, energy=1.0, genes=self._random_genes())
            self._init_rl_network(agent)
            self._load_rl_params(agent)
            self.rl_agents.append(agent)

    def _spawn_rl_agent(self) -> RLHerbivore:
        x = random.randrange(self.width)
        y = random.randrange(self.height)
        agent = RLHerbivore(x, y, energy=1.0, hydration=1.0, sleep=1.0, genes=self._random_genes())
        self._init_rl_network(agent)
        self._load_rl_params(agent)
        return agent

    def _seed_predators(self, count: int = 2) -> None:
        for _ in range(count):
            x = random.randrange(self.width)
            y = random.randrange(self.height)
            agent = RLHerbivore(x, y, energy=1.2, hydration=1.0, sleep=1.0, genes=self._random_genes())
            self._init_rl_network(agent)
            self._load_rl_params(agent, filename="rl_params_predator.json")
            self.predators.append(agent)

    def _random_genes(self, length: int = 4) -> List[float]:
        return [random.random() for _ in range(length)]

    def _gene_distance(self, g1: List[float], g2: List[float]) -> float:
        return sum(abs(a - b) for a, b in zip(g1, g2)) / max(1, len(g1))

    def _mix_genes(self, g1: List[float], g2: List[float]) -> List[float]:
        child = []
        for a, b in zip(g1, g2):
            mid = (a + b) / 2
            child.append(min(1.0, max(0.0, mid + random.uniform(-0.05, 0.05))))
        return child

    def _find_diverse_partner(self, agent: RLHerbivore, pool: List[RLHerbivore], threshold: float = 0.25) -> Optional[RLHerbivore]:
        candidates = [
            other
            for other in pool
            if other is not agent
            and self._gene_distance(agent.genes, other.genes) >= threshold
            and abs(other.x - agent.x) <= 1
            and abs(other.y - agent.y) <= 1
        ]
        return random.choice(candidates) if candidates else None

    def _neighbors(self, x: int, y: int, include_self: bool = False) -> List[Tuple[int, int]]:
        coords = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0 and not include_self:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    coords.append((nx, ny))
        return coords

    def add_plant(self, x: int, y: int, plant_type: int = 0) -> None:
        plant_type = max(0, min(len(self.plant_types) - 1, plant_type))
        cell = self.cells[y][x]
        cell.plant_stage = 1
        cell.plant_type = plant_type
        cell.health = 0.7
        cell.age = 0

    def tick(self, rain_enabled: bool) -> None:
        self.tick_count += 1
        self._update_time()
        self._update_temperature()
        self._evaporation_step()
        self._weather_step()
        if rain_enabled:
            self._rainfall_step()
        elif self.weather_state == "cloudy":
            self._drizzle_step()
        self._flow_step()
        self._groundwater_recharge()
        self._evaporation_step()
        self._plants_step()
        self._rl_herbivores_step()
        self._rl_predators_step()
        self._decay_sound()
        self._decay_scent()

    def _update_time(self) -> None:
        self.day_phase = (self.day_phase + self.day_speed) % 1.0
        self.season_phase = (self.season_phase + self.season_speed) % 1.0

    def _update_temperature(self) -> None:
        # Ornstein-Uhlenbeck style random walk for temperature and slow baseline drift.
        shock = random.gauss(0, self.temp_volatility)
        self.temp_trend += shock - self.temp_damping * self.temp_trend
        self.base_temp += random.gauss(0, self.temp_base_drift)
        self.base_temp = max(4.0, min(26.0, self.base_temp))
        diurnal = math.sin(self.day_phase * math.pi * 2) * self.day_temp_amp
        seasonal = math.sin(self.season_phase * math.pi * 2) * self.season_temp_amp
        self.global_temp = self.base_temp + self.temp_trend + diurnal + seasonal

    def _humidity_capacity(self) -> float:
        # Warmer air holds more moisture.
        return max(1.0, (self.global_temp + 15.0) * 0.4 * (self.width * self.height / 1000))

    def humidity(self) -> float:
        return max(0.0, min(1.0, self.atmosphere_moisture / self._humidity_capacity()))

    def sunlight_level(self) -> float:
        # Sinusoidal day curve; clipped to 0 at night.
        return max(0.0, math.sin(self.day_phase * math.pi))

    def total_liquid_water(self) -> float:
        return sum(cell.water for row in self.cells for cell in row)

    def _shade_multiplier(self, x: int, y: int) -> float:
        """Reduce sunlight if shaded by mature canopy nearby."""
        max_shade = 0.0
        for nx, ny in self._neighbors(x, y, include_self=True):
            cell = self.cells[ny][nx]
            if cell.plant_stage >= 2 and cell.plant_type is not None:
                pt = self.plant_types[cell.plant_type]
                max_shade = max(max_shade, pt.shade_strength)
        if max_shade <= 0:
            return 1.0
        return max(0.25, 1.0 - max_shade * 0.6)

    def _groundwater_recharge(self) -> None:
        """Slowly inject water into lowland cells to keep the world from desiccating."""
        for row in self.cells:
            for cell in row:
                if cell.height < 0.55 and cell.water < 0.05:
                    cell.water += 0.002
                # Fertility slowly recovers toward baseline.
                cell.fertility = min(0.5, cell.fertility + 0.0005)
                # Mycelium growth favored by cool + moist.
                if cell.mycelium > 0:
                    temp_factor = max(0.1, 1.3 - (self.global_temp - 10) * 0.05)
                    moisture_factor = min(1.8, 0.6 + cell.water * 14)
                    growth = 0.0015 * temp_factor * moisture_factor
                    cell.mycelium = min(1.0, cell.mycelium + growth)
                    # Decay if too dry or hot.
                    if cell.water < 0.01 or self.global_temp > 24:
                        cell.mycelium = max(0.0, cell.mycelium - 0.003)
                    if cell.mycelium < 0.02:
                        cell.mycelium = 0.0

    def _rainfall_step(self) -> None:
        if self.weather_state != "rain":
            return

        humidity = self.humidity()
        area = self.width * self.height
        available = min(self.atmosphere_moisture, area * (0.012 + humidity * 0.025) * self.rain_scale)
        if available <= 0:
            return
        per_cell = available / area
        rain_map = [[0.0 for _ in range(self.width)] for _ in range(self.height)]
        for y in range(self.height):
            for x in range(self.width):
                jitter = random.uniform(0.5, 1.2)
                drop = per_cell * jitter
                self.cells[y][x].water += drop
                rain_map[y][x] = drop
        self.atmosphere_moisture = max(0.0, self.atmosphere_moisture - available)
        self._runoff_step(rain_map)

    def _drizzle_step(self) -> None:
        """Light precipitation to keep humidity cycling even when not storming."""
        area = self.width * self.height
        available = min(self.atmosphere_moisture, area * 0.004 * self.rain_scale)
        if available <= 0:
            return
        per_cell = available / area
        for y in range(self.height):
            for x in range(self.width):
                self.cells[y][x].water += per_cell * random.uniform(0.5, 1.1)
        self.atmosphere_moisture = max(0.0, self.atmosphere_moisture - available)

    def _runoff_step(self, rain_map: List[List[float]]) -> None:
        """Push a portion of fresh rainfall downhill to help pooling in basins."""
        runoff_ratio = 0.9
        next_water = [[cell.water for cell in row] for row in self.cells]
        for y in range(self.height):
            for x in range(self.width):
                added = rain_map[y][x] * runoff_ratio
                if added <= 0:
                    continue
                current_level = self.cells[y][x].height + self.cells[y][x].water
                downslope = []
                for nx, ny in self._neighbors(x, y):
                    neighbor_level = self.cells[ny][nx].height + self.cells[ny][nx].water
                    if neighbor_level < current_level:
                        downslope.append((nx, ny, current_level - neighbor_level))
                if not downslope:
                    continue
                total = sum(d for _, _, d in downslope)
                if total <= 0:
                    continue
                for nx, ny, diff in downslope:
                    share = (diff / total) * added
                    next_water[ny][nx] += share
                    next_water[y][x] -= share
        for y in range(self.height):
            for x in range(self.width):
                self.cells[y][x].water = max(0.0, next_water[y][x])

    def _flow_step(self) -> None:
        next_water = [[cell.water for cell in row] for row in self.cells]
        for y in range(self.height):
            for x in range(self.width):
                cell = self.cells[y][x]
                current_level = cell.height + cell.water
                flows = []
                for nx, ny in self._neighbors(x, y):
                    neighbor = self.cells[ny][nx]
                    neighbor_level = neighbor.height + neighbor.water
                    if current_level > neighbor_level:
                        flows.append((nx, ny, current_level - neighbor_level))

                if not flows:
                    continue

                total_pressure = sum(diff for _, _, diff in flows)
                if total_pressure <= 0 or cell.water <= 0:
                    continue

                for nx, ny, diff in flows:
                    share = diff / total_pressure
                    amount = min(cell.water, diff * self.flow_rate * share)
                    next_water[ny][nx] += amount
                    next_water[y][x] -= amount
        for y in range(self.height):
            for x in range(self.width):
                self.cells[y][x].water = max(0.0, next_water[y][x])

    def _evaporation_step(self) -> None:
        sun = self.sunlight_level()
        for y, row in enumerate(self.cells):
            for x, cell in enumerate(row):
                shade_mult = self._shade_multiplier(x, y)
                local_temp = self.global_temp - (1.5 * (1 - shade_mult))
                temp_factor = 1 + (local_temp - 15.0) * 0.04
                sun_factor = 0.6 + sun * 0.5 * shade_mult
                plant_factor = 1 + (0.1 * cell.plant_stage)
                evap = min(cell.water, self.evap_rate * temp_factor * sun_factor * plant_factor)
                cell.water = max(0.0, cell.water - evap)
                self.atmosphere_moisture += evap
                if cell.mycelium > 0.1 and cell.dead_matter > 0:
                    decay = min(cell.dead_matter, 0.002 * (0.5 + sun * shade_mult))
                    cell.dead_matter -= decay
                    cell.fertility = min(1.0, cell.fertility + decay * 2)

    def _weather_step(self) -> None:
        # Stochastic state machine influenced by humidity.
        humidity = self.humidity()
        self.weather_timer -= 1
        if self.weather_timer > 0:
            return

        roll = random.random()
        if self.weather_state == "clear":
            chance_cloud = min(0.9, 0.05 + humidity * 0.7 + random.gauss(0, 0.04))
            if roll < chance_cloud:
                self.weather_state = "cloudy"
        elif self.weather_state == "cloudy":
            chance_rain = min(0.9, 0.05 + humidity * 0.8 + random.gauss(0, 0.05))
            chance_clear = max(0.05, 0.3 - humidity * 0.3 + random.gauss(0, 0.04))
            if roll < chance_rain:
                self.weather_state = "rain"
            elif roll < chance_rain + chance_clear:
                self.weather_state = "clear"
        elif self.weather_state == "rain":
            stop_rain = max(0.05, 0.3 - humidity * 0.5 + random.gauss(0, 0.05))
            if roll < stop_rain:
                self.weather_state = "cloudy"

        self.weather_timer = random.randint(12, 35)

    def _plants_step(self) -> None:
        sun = self.sunlight_level()
        for y in range(self.height):
            for x in range(self.width):
                cell = self.cells[y][x]
                traits = self.plant_types[cell.plant_type] if cell.plant_type is not None else None

                local_sun = sun * self._shade_multiplier(x, y)

                if cell.plant_stage == 0:
                    # Germinate from seed bank if conditions fit.
                    if cell.seed_bank:
                        for ptype, count in list(cell.seed_bank.items()):
                            if count <= 0:
                                continue
                            t = self.plant_types[ptype]
                            if cell.water > t.sprout_threshold and local_sun >= t.sunlight_need * 0.5:
                                cell.seed_bank[ptype] = max(0, count - 1)
                                self._start_plant(cell, ptype)
                                break
                    # Occasional wild germination
                    elif random.random() < 0.004:
                        ptype = random.randrange(len(self.plant_types))
                        t = self.plant_types[ptype]
                        if cell.water > t.sprout_threshold and local_sun >= t.sunlight_need * 0.5:
                            self._start_plant(cell, ptype)
                    continue

                if not traits:
                    self._clear_cell(cell)
                    continue

                cell.age += 1
                stress = (
                    (cell.water < traits.moisture_need)
                    or (local_sun < traits.sunlight_need)
                    or (cell.fertility < 0.3)
                )
                if stress:
                    cell.health -= traits.stress_decay
                else:
                    cell.health = min(1.0, cell.health + traits.recover_rate)

                if cell.health <= 0 or cell.age > traits.max_age:
                    self._seed_neighbors(x, y, cell.plant_type, count=3)
                    self._leave_dead_matter(x, y, cell)
                    self._clear_cell(cell)
                    continue

                if cell.plant_stage == 1 and cell.health > 0.6 and cell.water > traits.sprout_threshold * 1.5:
                    cell.plant_stage = 2

                if cell.plant_stage == 2:
                    if traits.fruiting and cell.health > traits.fruit_threshold and cell.water > traits.moisture_need * 1.5:
                        cell.fruits = min(traits.fruit_yield, cell.fruits + 1)
                    if cell.age > traits.mature_age and random.random() < traits.seed_burst_chance:
                        self._seed_neighbors(x, y, cell.plant_type, count=4)
                        cell.health -= 0.05
                    if random.random() < traits.spread_chance:
                        nx, ny = random.choice(self._neighbors(x, y))
                        target = self.cells[ny][nx]
                        if target.plant_stage == 0 and target.water > traits.sprout_threshold:
                            target.seed_bank[cell.plant_type] = target.seed_bank.get(cell.plant_type, 0) + 1

    def _start_plant(self, cell: CellState, plant_type: int) -> None:
        cell.plant_stage = 1
        cell.plant_type = plant_type
        cell.health = 0.7
        cell.age = 0
        cell.fruits = 0

    def _clear_cell(self, cell: CellState) -> None:
        cell.plant_stage = 0
        cell.plant_type = None
        cell.health = 0.0
        cell.age = 0
        cell.fallen_tree_dir = None
        cell.fruits = 0

    def _seed_neighbors(self, x: int, y: int, plant_type: int, count: int = 2) -> None:
        neighbors = self._neighbors(x, y, include_self=True)
        for _ in range(count):
            if not neighbors:
                break
            nx, ny = random.choice(neighbors)
            target = self.cells[ny][nx]
            target.seed_bank[plant_type] = target.seed_bank.get(plant_type, 0) + 1

    def _leave_dead_matter(self, x: int, y: int, cell: CellState) -> None:
        # Add dead biomass, encourage mycelium.
        cell.dead_matter += 0.05
        for nx, ny in self._neighbors(x, y, include_self=True):
            self.cells[ny][nx].mycelium = min(1.0, self.cells[ny][nx].mycelium + 0.05)
        if cell.plant_type is not None and self.plant_types[cell.plant_type].name == "Tree":
            self._fell_tree(x, y)

    def _fell_tree(self, x: int, y: int) -> None:
        # Trees fall in a direction influenced by height noise.
        directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        dx, dy = random.choice(directions)
        length = random.randint(2, 4)
        for i in range(1, length + 1):
            nx, ny = x + dx * i, y + dy * i
            if not (0 <= nx < self.width and 0 <= ny < self.height):
                break
            target = self.cells[ny][nx]
            target.dead_matter += 0.03
            target.mycelium = min(1.0, target.mycelium + 0.08)
            target.fallen_tree_dir = (dx, dy)

    def _herbivores_step(self) -> None:
        return

    def _rl_state(self, agent: RLHerbivore) -> Tuple[int, int, int, int, int, int, int, int, int]:
        cell = self.cells[agent.y][agent.x]
        has_fruit = 1 if cell.fruits > 0 else 0
        has_plant = 1 if cell.plant_stage > 0 else 0
        water_bin = 0 if cell.water < 0.02 else (1 if cell.water < 0.08 else 2)
        shade_bin = 0 if self._shade_multiplier(agent.x, agent.y) > 0.8 else 1
        hydration_bin = 0 if agent.hydration < 0.4 else (1 if agent.hydration < 0.8 else 2)
        vis_fruit, vis_plants = self._vision_cone_features(agent.x, agent.y, agent.heading)
        sleep_bin = 0 if agent.sleep < 0.4 else (1 if agent.sleep < 0.8 else 2)
        audio_bin = self._audio_level(agent.x, agent.y)
        scent_bin = self._scent_level(agent.x, agent.y)
        return (has_fruit, has_plant, water_bin, shade_bin, vis_fruit, vis_plants, hydration_bin, sleep_bin, audio_bin, scent_bin)

    def _rl_state_vector(self, state: Tuple[int, int, int, int, int, int, int, int, int, int]) -> List[float]:
        return [float(v) for v in state]

    def _init_rl_network(self, agent: RLHerbivore) -> None:
        input_size = 10
        h1 = agent.hidden1_size
        h2 = agent.hidden2_size
        actions = 6  # includes "call"
        rand = lambda: random.uniform(-0.1, 0.1)
        agent.w1 = [[rand() for _ in range(input_size)] for _ in range(h1)]
        agent.b1 = [0.0 for _ in range(h1)]
        agent.w2 = [[rand() for _ in range(h1)] for _ in range(h2)]
        agent.b2 = [0.0 for _ in range(h2)]
        agent.w3 = [[rand() for _ in range(h2)] for _ in range(actions)]
        agent.b3 = [0.0 for _ in range(actions)]

    def _rl_forward(self, agent: RLHerbivore, state_vec: List[float]) -> Tuple[List[float], List[float], List[float]]:
        # Two tanh hidden layers, linear outputs.
        h1 = []
        for i in range(agent.hidden1_size):
            s = sum(agent.w1[i][j] * state_vec[j] for j in range(len(state_vec))) + agent.b1[i]
            h1.append(math.tanh(s))
        h2 = []
        for i in range(agent.hidden2_size):
            s = sum(agent.w2[i][j] * h1[j] for j in range(agent.hidden1_size)) + agent.b2[i]
            h2.append(math.tanh(s))
        outputs = []
        for i in range(len(agent.w3)):
            s = sum(agent.w3[i][j] * h2[j] for j in range(agent.hidden2_size)) + agent.b3[i]
            outputs.append(s)
        return h1, h2, outputs

    def _rl_choose_action(self, agent: RLHerbivore, state: Tuple[int, int, int, int, int, int, int, int, int, int]) -> Tuple[int, List[float], List[float], List[float]]:
        actions = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), ("call", "call")]
        state_vec = self._rl_state_vector(state)
        # Re-init network if shape mismatch (e.g., newly spawned without weights).
        if not agent.w1 or len(agent.w1[0]) != len(state_vec) or len(agent.w3) != len(actions):
            self._init_rl_network(agent)
        h1, h2, q_vals = self._rl_forward(agent, state_vec)
        if random.random() < agent.epsilon:
            idx = random.randrange(len(actions))
        else:
            max_q = max(q_vals)
            best = [i for i, v in enumerate(q_vals) if v == max_q]
            idx = random.choice(best)
        return idx, h1, h2, q_vals

    def _rl_update(
        self,
        agent: RLHerbivore,
        state_vec: List[float],
        h1: List[float],
        h2: List[float],
        q_vals: List[float],
        action_idx: int,
        reward: float,
        next_state_vec: List[float],
        reproduced: bool,
    ) -> None:
        _, _, next_q_vals = self._rl_forward(agent, next_state_vec)
        target = reward + agent.gamma * max(next_q_vals)
        td_error = target - q_vals[action_idx]

        # Backprop for a single action (semi-gradient TD) through two layers.
        grad_out = [0.0] * len(q_vals)
        grad_out[action_idx] = 1.0
        lr = agent.alpha

        # Update output (w3/b3).
        for i in range(len(agent.w3)):
            for j in range(agent.hidden2_size):
                agent.w3[i][j] += lr * td_error * grad_out[i] * h2[j]
            agent.b3[i] += lr * td_error * grad_out[i]

        # Backprop into hidden2.
        grad_h2 = [0.0] * agent.hidden2_size
        for j in range(agent.hidden2_size):
            grad_h2[j] = sum(agent.w3[i][j] * grad_out[i] for i in range(len(agent.w3)))
            grad_h2[j] *= (1 - h2[j] ** 2)

        # Update w2/b2.
        for j in range(agent.hidden2_size):
            for k in range(agent.hidden1_size):
                agent.w2[j][k] += lr * td_error * grad_h2[j] * h1[k]
            agent.b2[j] += lr * td_error * grad_h2[j]

        # Backprop into hidden1.
        grad_h1 = [0.0] * agent.hidden1_size
        for j in range(agent.hidden1_size):
            grad_h1[j] = sum(agent.w2[k][j] * grad_h2[k] for k in range(agent.hidden2_size))
            grad_h1[j] *= (1 - h1[j] ** 2)

        for j in range(agent.hidden1_size):
            for k in range(len(state_vec)):
                agent.w1[j][k] += lr * td_error * grad_h1[j] * state_vec[k]
            agent.b1[j] += lr * td_error * grad_h1[j]

        loss_metric = max(0.0, 1.0 - agent.energy) - (0.3 if reproduced else 0.0)
        loss_metric += abs(td_error) * 0.1
        self.rl_losses.append(loss_metric)
        if len(self.rl_losses) > 300:
            self.rl_losses = self.rl_losses[-300:]

    def _save_rl_params(self, filename: str = "rl_params.json") -> None:
        if not self.rl_agents:
            return
        agent = self.rl_agents[0]
        data = {
            "epsilon": agent.epsilon,
            "alpha": agent.alpha,
            "gamma": agent.gamma,
            "tick": self.tick_count,
            "loss_samples": self.rl_losses[-50:],
            "w1": agent.w1,
            "b1": agent.b1,
            "w2": agent.w2,
            "b2": agent.b2,
            "w3": agent.w3,
            "b3": agent.b3,
            "genes": agent.genes,
        }
        try:
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(data, f)
        except OSError:
            pass

    def _load_rl_params(self, agent: RLHerbivore, filename: str = "rl_params.json") -> None:
        try:
            with open(filename, "r", encoding="utf-8") as f:
                data = json.load(f)
            agent.epsilon = data.get("epsilon", agent.epsilon)
            agent.alpha = data.get("alpha", agent.alpha)
            agent.gamma = data.get("gamma", agent.gamma)
            agent.w1 = data.get("w1", agent.w1)
            agent.b1 = data.get("b1", agent.b1)
            agent.w2 = data.get("w2", agent.w2)
            agent.b2 = data.get("b2", agent.b2)
            agent.w3 = data.get("w3", agent.w3)
            agent.b3 = data.get("b3", agent.b3)
            agent.genes = data.get("genes", agent.genes)
        except (OSError, json.JSONDecodeError):
            pass

    def _vision_cone_features(self, x: int, y: int, heading: Tuple[int, int]) -> Tuple[int, int]:
        """Return coarse fruit/plant bins seen in a 3x3 cone in the heading direction."""
        dx, dy = heading
        if dx == 0 and dy == 0:
            dx, dy = 1, 0
        cells = []
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                if ox == 0 and oy == 0:
                    continue
                dot = ox * dx + oy * dy
                if dot <= 0:
                    continue
                nx, ny = x + ox, y + oy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    cells.append(self.cells[ny][nx])
        fruits = sum(1 for c in cells if c.fruits > 0)
        plants = sum(1 for c in cells if c.plant_stage > 0)
        fruit_bin = 0 if fruits == 0 else (1 if fruits < 2 else 2)
        plant_bin = 0 if plants == 0 else (1 if plants < 3 else 2)
        return fruit_bin, plant_bin

    def _emit_sound(self, x: int, y: int, strength: float = 1.2, radius: int = 6) -> None:
        for oy in range(-radius, radius + 1):
            for ox in range(-radius, radius + 1):
                nx, ny = x + ox, y + oy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    dist = max(1, abs(ox) + abs(oy))
                    self.sound_map[ny][nx] += strength / dist

    def _audio_level(self, x: int, y: int, radius: int = 1) -> int:
        total = 0.0
        count = 0
        for oy in range(-radius, radius + 1):
            for ox in range(-radius, radius + 1):
                nx, ny = x + ox, y + oy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    total += self.sound_map[ny][nx]
                    count += 1
        avg = total / max(1, count)
        if avg < 0.2:
            return 0
        if avg < 0.6:
            return 1
        return 2

    def _decay_sound(self) -> None:
        for y in range(self.height):
            for x in range(self.width):
                self.sound_map[y][x] = max(0.0, self.sound_map[y][x] * 0.7 - 0.02)

    def _drop_scent(self, x: int, y: int, intensity: float = 0.5) -> None:
        self.scent_map[y][x] += intensity

    def _scent_level(self, x: int, y: int, radius: int = 1) -> int:
        total = 0.0
        count = 0
        for oy in range(-radius, radius + 1):
            for ox in range(-radius, radius + 1):
                nx, ny = x + ox, y + oy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    total += self.scent_map[ny][nx]
                    count += 1
        avg = total / max(1, count)
        if avg < 0.2:
            return 0
        if avg < 0.6:
            return 1
        return 2

    def _decay_scent(self) -> None:
        for y in range(self.height):
            for x in range(self.width):
                self.scent_map[y][x] = max(0.0, self.scent_map[y][x] * 0.98 - 0.002)

    def _rl_herbivores_step(self) -> None:
        actions = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), ("call", "call")]
        survivors: List[RLHerbivore] = []
        for agent in self.rl_agents:
            agent.energy -= 0.004
            agent.hydration -= 0.01
            agent.sleep -= 0.008
            state = self._rl_state(agent)
            action_idx, h1, h2, q_vals = self._rl_choose_action(agent, state)
            if action_idx == 5:
                self._emit_sound(agent.x, agent.y, strength=1.0)
                reward = (agent.energy - 1.0) * 0.1 + (agent.hydration - 1.0) * 0.1 + (agent.sleep - 1.0) * 0.1
                reproduced = False
            else:
                dx, dy = actions[action_idx]
                nx, ny = agent.x + dx, agent.y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    agent.x, agent.y = nx, ny
                    if dx != 0 or dy != 0:
                        agent.heading = (dx, dy)
                    self._drop_scent(agent.x, agent.y, intensity=0.6)

                cell = self.cells[agent.y][agent.x]
                reward = (agent.energy - 1.0) * 0.1 + (agent.hydration - 1.0) * 0.1 + (agent.sleep - 1.0) * 0.1
                if agent.energy < 0.6:
                    reward -= (0.6 - agent.energy) * 0.8
                reproduced = False

                # Eat plants or fruits.
                if cell.fruits > 0 and cell.plant_type is not None:
                    cell.fruits -= 1
                    agent.energy += 0.35
                    reward += 0.6
                    agent.stomach[cell.plant_type] = agent.stomach.get(cell.plant_type, 0) + 1
                elif cell.plant_stage > 0 and cell.plant_type is not None:
                    cell.health -= 0.25
                    agent.energy += 0.15
                    reward += 0.2
                    if cell.health <= 0.05:
                        self._leave_dead_matter(agent.x, agent.y, cell)
                        self._clear_cell(cell)

                # Drink water if present.
                if cell.water > 0.03:
                    drink = min(0.3, cell.water)
                    cell.water -= drink
                    agent.hydration = min(1.5, agent.hydration + 0.4)
                    agent.energy = min(2.0, agent.energy + 0.1)
                    reward += 0.4

                # Dung drop and seed dispersal.
                if agent.stomach and random.random() < 0.2:
                    for ptype, count in list(agent.stomach.items()):
                        if count <= 0:
                            continue
                        drop = random.randint(1, count)
                        cell.seed_bank[ptype] = cell.seed_bank.get(ptype, 0) + drop
                        agent.stomach[ptype] = max(0, count - drop)
                        cell.fertility = min(1.0, cell.fertility + 0.02 * drop)
                        cell.dead_matter += 0.01 * drop
                        reward += 0.05

                # Resting if low sleep: no movement handled via action (0,0) so just reward.
                if action_idx == 0:
                    agent.sleep = min(1.2, agent.sleep + 0.05)
                    reward += 0.2
                    agent.energy = min(2.0, agent.energy + 0.02)

                # Mating if diverse partner nearby.
                partner = self._find_diverse_partner(agent, self.rl_agents)
                if partner and agent.energy > 1.3 and random.random() < 0.05:
                    spawn = random.choice(self._neighbors(agent.x, agent.y, include_self=True))
                    offspring_genes = self._mix_genes(agent.genes, partner.genes)
                    offspring = RLHerbivore(
                        spawn[0],
                        spawn[1],
                        energy=0.8,
                        hydration=0.9,
                        sleep=0.9,
                        heading=agent.heading,
                        genes=offspring_genes,
                    )
                    self._init_rl_network(offspring)
                    self.rl_agents.append(offspring)
                    agent.energy -= 0.4
                    reward += 0.8
                    reproduced = True
                elif partner:
                    reward += 0.05

            # Death condition.
            if agent.energy <= 0.05 or agent.hydration <= 0.05 or agent.sleep <= 0.05:
                reward -= 2.0
                next_vec = self._rl_state_vector(state)
                self._rl_update(agent, self._rl_state_vector(state), h1, h2, q_vals, action_idx, reward, next_vec, reproduced)
                self.rl_losses.append(2.0)
                survivors.append(self._spawn_rl_agent())
                continue

            next_state = self._rl_state(agent)
            self._rl_update(
                agent,
                self._rl_state_vector(state),
                h1,
                h2,
                q_vals,
                action_idx,
                reward,
                self._rl_state_vector(next_state),
                reproduced,
            )
            # Cap maximums but allow depletion for death handling.
            agent.energy = min(2.0, agent.energy)
            agent.hydration = min(1.5, agent.hydration)
            agent.sleep = min(1.2, agent.sleep)
            survivors.append(agent)
        self.rl_agents = survivors
        if self.tick_count % 200 == 0:
            self._save_rl_params()

    def _rl_predators_step(self) -> None:
        actions = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), ("call", "call")]
        survivors: List[RLHerbivore] = []
        for agent in self.predators:
            agent.energy -= 0.006
            agent.hydration -= 0.012
            agent.sleep -= 0.01
            state = self._rl_state(agent)
            action_idx, h1, h2, q_vals = self._rl_choose_action(agent, state)
            if action_idx == 5:
                self._emit_sound(agent.x, agent.y, strength=1.2)
                reward = (agent.energy - 1.0) * 0.1 + (agent.hydration - 1.0) * 0.1 + (agent.sleep - 1.0) * 0.1
                reproduced = False
            else:
                dx, dy = actions[action_idx]
                nx, ny = agent.x + dx, agent.y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    agent.x, agent.y = nx, ny
                    if dx != 0 or dy != 0:
                        agent.heading = (dx, dy)
                    self._drop_scent(agent.x, agent.y, intensity=0.8)

                cell = self.cells[agent.y][agent.x]
                reward = (agent.energy - 1.0) * 0.1 + (agent.hydration - 1.0) * 0.1 + (agent.sleep - 1.0) * 0.1
                reproduced = False

                # Hunt RL herbivores.
                prey = [h for h in self.rl_agents if h.x == agent.x and h.y == agent.y]
                if prey:
                    take = prey[0]
                    self.rl_agents.remove(take)
                    agent.energy += 0.5
                    agent.hydration += 0.2
                    reward += 0.8

                # Drink water.
                if cell.water > 0.03:
                    drink = min(0.3, cell.water)
                    cell.water -= drink
                    agent.hydration = min(1.5, agent.hydration + 0.4)
                    agent.energy = min(2.0, agent.energy + 0.05)
                    reward += 0.3

                # Rest.
                if action_idx == 0:
                    agent.sleep = min(1.2, agent.sleep + 0.05)
                    reward += 0.1

                partner = self._find_diverse_partner(agent, self.predators)
                if partner and agent.energy > 1.4 and random.random() < 0.02:
                    neighbors = self._neighbors(agent.x, agent.y, include_self=True)
                    spawn = random.choice(neighbors)
                    offspring_genes = self._mix_genes(agent.genes, partner.genes)
                    offspring = RLHerbivore(spawn[0], spawn[1], energy=0.9, hydration=0.9, sleep=0.9, heading=agent.heading, genes=offspring_genes)
                    self._init_rl_network(offspring)
                    self.predators.append(offspring)
                    agent.energy -= 0.4
                    reward += 0.7
                    reproduced = True
                elif partner:
                    reward += 0.05

            if agent.energy <= 0.05 or agent.hydration <= 0.05 or agent.sleep <= 0.05:
                reward -= 2.0
                self._rl_update(agent, self._rl_state_vector(state), h1, h2, q_vals, action_idx, reward, self._rl_state_vector(state), reproduced)
                self.rl_losses.append(2.0)
                survivors.append(self._spawn_rl_agent())
                continue

            next_state = self._rl_state(agent)
            self._rl_update(agent, self._rl_state_vector(state), h1, h2, q_vals, action_idx, reward, self._rl_state_vector(next_state), reproduced)
            agent.energy = min(2.0, agent.energy)
            agent.hydration = min(1.5, agent.hydration)
            agent.sleep = min(1.2, agent.sleep)
            survivors.append(agent)
        self.predators = survivors


# --- GUI -------------------------------------------------------------------


class EcosystemApp:
    def __init__(self, root: tk.Tk, grid_size: Tuple[int, int] = (96, 72), cell_px: int = 8):
        self.root = root
        self.root.title("Ecosystem Simulator")
        self.cell_px = cell_px
        self.world = World(*grid_size)

        self.is_running = False
        self.place_mode = tk.BooleanVar(value=False)
        self.rain_toggle = tk.BooleanVar(value=True)
        self.speed_ms = tk.DoubleVar(value=25.0)
        self.rain_intensity_var = tk.DoubleVar(value=self.world.rain_scale)
        self.status_var = tk.StringVar(value=self._status_text())
        self.rl_metrics_var = tk.StringVar(value="")
        self.selected_type_name = tk.StringVar(value="")
        self.day_speed_var = tk.DoubleVar(value=self.world.day_speed)
        self.season_speed_var = tk.DoubleVar(value=self.world.season_speed)
        self.season_amp_var = tk.DoubleVar(value=self.world.season_temp_amp)
        self.day_amp_var = tk.DoubleVar(value=self.world.day_temp_amp)

        self.canvas = tk.Canvas(
            root,
            width=grid_size[0] * cell_px,
            height=grid_size[1] * cell_px,
            highlightthickness=0,
            bg="#111",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Button-1>", self._on_click)

        controls = tk.Frame(root)
        controls.grid(row=0, column=1, sticky="ns")

        tk.Button(controls, text="Start", command=self.start).pack(fill="x", padx=6, pady=4)
        tk.Button(controls, text="Pause", command=self.pause).pack(fill="x", padx=6, pady=4)
        tk.Button(controls, text="Step once", command=self.step_once).pack(fill="x", padx=6, pady=4)

        tk.Label(controls, text="Speed (ms delay, left=slow → right=hardware-limited)").pack()
        tk.Scale(
            controls,
            from_=1000.0,
            to=1.0,
            resolution=0.5,
            orient="horizontal",
            variable=self.speed_ms,
        ).pack(fill="x", padx=6, pady=2)

        tk.Checkbutton(
            controls, text="Rainfall", variable=self.rain_toggle, command=self._update_rain_state
        ).pack(fill="x", padx=6, pady=4)

        tk.Label(controls, text="Rain release scale").pack()
        tk.Scale(
            controls,
            from_=0.0,
            to=0.6,
            resolution=0.01,
            orient="horizontal",
            variable=self.rain_intensity_var,
            command=self._update_rain_state,
        ).pack(fill="x", padx=6, pady=2)

        tk.Checkbutton(controls, text="Planting mode", variable=self.place_mode).pack(
            fill="x", padx=6, pady=4
        )

        tk.Label(controls, textvariable=self.status_var, justify="left").pack(
            fill="x", padx=6, pady=8
        )

        self.stats_canvas = tk.Canvas(controls, width=140, height=110, bg="#222", highlightthickness=0)
        self.stats_canvas.pack(fill="x", padx=6, pady=4)
        self.rl_canvas = tk.Canvas(controls, width=140, height=60, bg="#111", highlightthickness=0)
        self.rl_canvas.pack(fill="x", padx=6, pady=4)
        tk.Label(controls, textvariable=self.rl_metrics_var, justify="left").pack(fill="x", padx=6, pady=4)

        tk.Label(controls, text="Plant type").pack()
        options = [pt.name for pt in self.world.plant_types]
        if options:
            self.selected_type_name.set(options[0])
        tk.OptionMenu(controls, self.selected_type_name, *options).pack(fill="x", padx=6, pady=4)

        tk.Label(controls, text="Day speed").pack()
        tk.Scale(
            controls,
            from_=0.005,
            to=0.05,
            resolution=0.001,
            orient="horizontal",
            variable=self.day_speed_var,
            command=self._update_cycles,
        ).pack(fill="x", padx=6, pady=2)

        tk.Label(controls, text="Season speed").pack()
        tk.Scale(
            controls,
            from_=0.0005,
            to=0.01,
            resolution=0.0005,
            orient="horizontal",
            variable=self.season_speed_var,
            command=self._update_cycles,
        ).pack(fill="x", padx=6, pady=2)

        tk.Label(controls, text="Season amplitude").pack()
        tk.Scale(
            controls,
            from_=0.0,
            to=10.0,
            resolution=0.5,
            orient="horizontal",
            variable=self.season_amp_var,
            command=self._update_cycles,
        ).pack(fill="x", padx=6, pady=2)

        tk.Label(controls, text="Day amplitude").pack()
        tk.Scale(
            controls,
            from_=0.0,
            to=8.0,
            resolution=0.5,
            orient="horizontal",
            variable=self.day_amp_var,
            command=self._update_cycles,
        ).pack(fill="x", padx=6, pady=2)

        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        self.draw()

    def start(self) -> None:
        if not self.is_running:
            self.is_running = True
            self._loop()

    def pause(self) -> None:
        self.is_running = False

    def step_once(self) -> None:
        self.world.tick(rain_enabled=self.rain_toggle.get())
        self.draw()

    def _loop(self) -> None:
        if not self.is_running:
            return
        self.world.tick(rain_enabled=self.rain_toggle.get())
        self.draw()
        delay = max(1.0, float(self.speed_ms.get()))
        self.root.after(int(delay), self._loop)

    def _on_click(self, event) -> None:
        grid_x = event.x // self.cell_px
        grid_y = event.y // self.cell_px
        if 0 <= grid_x < self.world.width and 0 <= grid_y < self.world.height:
            if self.place_mode.get():
                self.world.add_plant(grid_x, grid_y, plant_type=self._selected_type_index())
                self.draw()

    def _update_rain_state(self, *_args) -> None:
        self.world.rain_scale = self.rain_intensity_var.get()
        self._update_cycles()

    def draw(self) -> None:
        self.canvas.delete("all")
        for y, row in enumerate(self.world.cells):
            for x, cell in enumerate(row):
                x0 = x * self.cell_px
                y0 = y * self.cell_px
                x1 = x0 + self.cell_px
                y1 = y0 + self.cell_px
                base_color = self._height_color(cell.height)
                water_color = self._water_overlay(cell.water, base_color)
                final_color = water_color
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=final_color, outline="")
                self._draw_mycelium_heat(x, y, x0, y0, x1, y1)
                self._draw_audio_heat(x, y, x0, y0, x1, y1)
                if cell.plant_stage:
                    if cell.plant_type is not None and 0 <= cell.plant_type < len(self.world.plant_types):
                        pt = self.world.plant_types[cell.plant_type]
                        plant_color = pt.color_mature if cell.plant_stage == 2 else pt.color_sprout
                        size_factor = 0.15 if pt.name == "Tree" and cell.plant_stage == 2 else 0.3
                    else:
                        plant_color = "#8bc34a"
                        size_factor = 0.3
                    margin = self.cell_px * size_factor
                    if pt and pt.name == "Tree" and cell.plant_stage == 2:
                        # Distinctive tree marker: small trunk + canopy.
                        canopy_margin = self.cell_px * 0.1
                        trunk_w = max(1, int(self.cell_px * 0.2))
                        trunk_h = max(1, int(self.cell_px * 0.4))
                        cx = (x0 + x1) / 2
                        cy = (y0 + y1) / 2
                        self.canvas.create_oval(
                            x0 + canopy_margin,
                            y0 + canopy_margin,
                            x1 - canopy_margin,
                            y1 - canopy_margin,
                            fill=plant_color,
                            outline="",
                        )
                        self.canvas.create_rectangle(
                            cx - trunk_w / 2,
                            cy,
                            cx + trunk_w / 2,
                            cy + trunk_h,
                            fill="#5d4037",
                            outline="",
                        )
                    else:
                        self.canvas.create_oval(
                            x0 + margin,
                            y0 + margin,
                            x1 - margin,
                            y1 - margin,
                        fill=plant_color,
                        outline="",
                    )
        for herb in self.world.herbivores:
            x0 = herb.x * self.cell_px
            y0 = herb.y * self.cell_px
            x1 = x0 + self.cell_px
            y1 = y0 + self.cell_px
            self.canvas.create_oval(
                x0 + self.cell_px * 0.25,
                y0 + self.cell_px * 0.25,
                x1 - self.cell_px * 0.25,
                y1 - self.cell_px * 0.25,
                fill="#ff7043",
                outline="",
            )
        for agent in self.world.rl_agents:
            x0 = agent.x * self.cell_px
            y0 = agent.y * self.cell_px
            x1 = x0 + self.cell_px
            y1 = y0 + self.cell_px
            self.canvas.create_polygon(
                x0 + self.cell_px * 0.2,
                y1 - self.cell_px * 0.2,
                x1 - self.cell_px * 0.2,
                y1 - self.cell_px * 0.2,
                (x0 + x1) / 2,
                y0 + self.cell_px * 0.2,
                fill="#ffb74d",
                outline="",
            )
        for predator in self.world.predators:
            x0 = predator.x * self.cell_px
            y0 = predator.y * self.cell_px
            x1 = x0 + self.cell_px
            y1 = y0 + self.cell_px
            self.canvas.create_rectangle(
                x0 + self.cell_px * 0.25,
                y0 + self.cell_px * 0.25,
                x1 - self.cell_px * 0.25,
                y1 - self.cell_px * 0.25,
                fill="#ff5722",
                outline="",
            )
            self._draw_vision_cone(predator, fill="#ff5722", radius=2)
        for agent in self.world.rl_agents:
            x0 = agent.x * self.cell_px
            y0 = agent.y * self.cell_px
            x1 = x0 + self.cell_px
            y1 = y0 + self.cell_px
            self.canvas.create_polygon(
                x0 + self.cell_px * 0.2,
                y1 - self.cell_px * 0.2,
                x1 - self.cell_px * 0.2,
                y1 - self.cell_px * 0.2,
                (x0 + x1) / 2,
                y0 + self.cell_px * 0.2,
                fill="#ffb74d",
                outline="",
            )
            self._draw_vision_cone(agent, fill="#ffb74d", radius=2)
        self._draw_contours()
        self.status_var.set(self._status_text())
        self._draw_stats()
        self._draw_rl_chart()
        self.rl_metrics_var.set(self._rl_metrics_text())

    def _height_color(self, h: float) -> str:
        # Blend from brown lowlands to green highlands.
        h_clamped = max(0.0, min(1.0, h))
        low = (110, 85, 60)
        high = (40, 120, 60)
        r = int(low[0] + (high[0] - low[0]) * h_clamped)
        g = int(low[1] + (high[1] - low[1]) * h_clamped)
        b = int(low[2] + (high[2] - low[2]) * h_clamped)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _water_overlay(self, amount: float, base_hex: str) -> str:
        amount = max(0.0, min(0.5, amount)) / 0.5
        br, bg, bb = int(base_hex[1:3], 16), int(base_hex[3:5], 16), int(base_hex[5:7], 16)
        wr, wg, wb = 40, 120, 200
        r = int(br * (1 - amount) + wr * amount)
        g = int(bg * (1 - amount) + wg * amount)
        b = int(bb * (1 - amount) + wb * amount)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _mycelium_overlay(self, intensity: float) -> Dict[str, str]:
        """Return color/stipple for mycelium heat map without blocking plants."""
        clamped = max(0.0, min(1.0, intensity))
        color = "#d8b3ff" if clamped < 0.6 else "#c18bff"
        if clamped < 0.25:
            stipple = "gray50"
        elif clamped < 0.6:
            stipple = "gray25"
        else:
            stipple = "gray12"
        return {"color": color, "stipple": stipple}

    def _draw_mycelium_heat(self, x: int, y: int, x0: int, y0: int, x1: int, y1: int) -> None:
        val = self.world.cells[y][x].mycelium
        if val < 0.01:
            return
        neighbors = []
        for ny in range(max(0, y - 1), min(self.world.height, y + 2)):
            for nx in range(max(0, x - 1), min(self.world.width, x + 2)):
                neighbors.append(self.world.cells[ny][nx].mycelium)
        avg = (sum(neighbors) / len(neighbors)) if neighbors else val
        overlay = self._mycelium_overlay((val + avg) / 2)
        self.canvas.create_rectangle(
            x0,
            y0,
            x1,
            y1,
            outline="",
            fill=overlay["color"],
            stipple=overlay["stipple"],
        )

    def _draw_audio_heat(self, x: int, y: int, x0: int, y0: int, x1: int, y1: int) -> None:
        level = self.world.sound_map[y][x] + self.world.scent_map[y][x] * 0.5
        if level < 0.15:
            return
        clamped = min(1.0, level / 2.0)
        if clamped < 0.4:
            color = "#64b5f6"
            stipple = "gray75"
        elif clamped < 0.7:
            color = "#42a5f5"
            stipple = "gray50"
        else:
            color = "#1e88e5"
            stipple = "gray25"
        self.canvas.create_rectangle(
            x0,
            y0,
            x1,
            y1,
            outline="",
            fill=color,
            stipple=stipple,
        )

    def _status_text(self) -> str:
        humidity_pct = int(self.world.humidity() * 100)
        hour = int(self.world.day_phase * 24) % 24
        season_pct = int(self.world.season_phase * 100)
        liquid = self.world.total_liquid_water()
        atm = self.world.atmosphere_moisture
        return (
            f"Weather: {self.world.weather_state.title()}\n"
            f"Temp: {self.world.global_temp:.1f}°C\n"
            f"Humidity: {humidity_pct}%\n"
            f"Time: {hour:02d}:00\n"
            f"Season: {season_pct}%\n"
            f"Water (ground/atm): {liquid:.1f} / {atm:.1f}"
        )

    def _selected_type_index(self) -> int:
        name = self.selected_type_name.get()
        for idx, pt in enumerate(self.world.plant_types):
            if pt.name == name:
                return idx
        return 0

    def _update_cycles(self, *_args) -> None:
        self.world.day_speed = self.day_speed_var.get()
        self.world.season_speed = self.season_speed_var.get()
        self.world.season_temp_amp = self.season_amp_var.get()
        self.world.day_temp_amp = self.day_amp_var.get()

    def _draw_contours(self, step: float = 0.05) -> None:
        """Overlay smoother contour lines using a simple marching-squares pass."""
        color = "#d9c59a"
        levels = [i * step for i in range(1, int(1 / step) + 2)]
        w, h = self.world.width, self.world.height
        heights = self.world.cells

        def interp(p1, p2, v1, v2, level):
            if v1 == v2:
                return (p1 + p2) / 2
            t = (level - v1) / (v2 - v1)
            return p1 + t * (p2 - p1)

        for level in levels:
            for y in range(h - 1):
                for x in range(w - 1):
                    h00 = heights[y][x].height
                    h10 = heights[y][x + 1].height
                    h01 = heights[y + 1][x].height
                    h11 = heights[y + 1][x + 1].height
                    idx = 0
                    idx |= 1 if h00 > level else 0
                    idx |= 2 if h10 > level else 0
                    idx |= 4 if h11 > level else 0
                    idx |= 8 if h01 > level else 0
                    if idx == 0 or idx == 15:
                        continue

                    x0, y0 = x * self.cell_px, y * self.cell_px
                    x1, y1 = (x + 1) * self.cell_px, (y + 1) * self.cell_px
                    mid_top = (interp(x0, x1, h00, h10, level), y0)
                    mid_right = (x1, interp(y0, y1, h10, h11, level))
                    mid_bottom = (interp(x0, x1, h01, h11, level), y1)
                    mid_left = (x0, interp(y0, y1, h00, h01, level))

                    cases = {
                        1: [mid_left, mid_top],
                        2: [mid_top, mid_right],
                        3: [mid_left, mid_right],
                        4: [mid_right, mid_bottom],
                        5: [mid_left, mid_bottom, mid_top, mid_right],
                        6: [mid_top, mid_bottom],
                        7: [mid_left, mid_bottom],
                        8: [mid_bottom, mid_left],
                        9: [mid_top, mid_bottom],
                        10: [mid_top, mid_right, mid_bottom, mid_left],
                        11: [mid_bottom, mid_right],
                        12: [mid_right, mid_left],
                        13: [mid_right, mid_top],
                        14: [mid_top, mid_left],
                    }
                    segments = cases.get(idx, [])
                    for i in range(0, len(segments), 2):
                        p1, p2 = segments[i], segments[i + 1]
                        self.canvas.create_line(
                            p1[0], p1[1], p2[0], p2[1], fill=color, width=1, smooth=True
                        )

    def _draw_stats(self) -> None:
        total = self.world.width * self.world.height
        counts: Dict[str, int] = {pt.name: 0 for pt in self.world.plant_types}
        mycelium_cells = 0
        herb_count = 0
        for row in self.world.cells:
            for c in row:
                if c.plant_stage > 0 and c.plant_type is not None:
                    pt = self.world.plant_types[c.plant_type]
                    counts[pt.name] += 1
                if c.mycelium > 0.05:
                    mycelium_cells += 1

        bars = []
        for pt in self.world.plant_types:
            bars.append((pt.name, counts.get(pt.name, 0), pt.color_mature))
        bars.append(("Mycelium", mycelium_cells, "#c9a0ff"))
        bars.append(("RL herb", len(self.world.rl_agents), "#ffb74d"))
        bars.append(("Predators", len(self.world.predators), "#ff5722"))

        w, h = 140, 110
        self.stats_canvas.delete("all")
        max_val = max(1, max(v for _, v, _ in bars))
        gap_ratio = 0.35
        bar_width = w / (len(bars) + (len(bars) - 1) * gap_ratio + 0.2)
        gap = bar_width * gap_ratio
        total_width = len(bars) * bar_width + (len(bars) - 1) * gap
        start_x = (w - total_width) / 2
        for i, (label, val, color) in enumerate(bars):
            x = start_x + i * (bar_width + gap)
            bar_h = (val / max_val) * (h - 30)
            self.stats_canvas.create_rectangle(
                x,
                h - bar_h - 15,
                x + bar_width,
                h - 15,
                fill=color,
                outline="",
            )
            self.stats_canvas.create_text(
                x + bar_width / 2,
                h - 5,
                text=label,
                fill="#eee",
                font=("TkDefaultFont", 8),
            )
            self.stats_canvas.create_text(
                x + bar_width / 2,
                h - bar_h - 22,
                text=str(val),
                fill="#ddd",
                font=("TkDefaultFont", 8),
            )

    def _draw_rl_chart(self) -> None:
        w, h = 140, 60
        self.rl_canvas.delete("all")
        losses = self.world.rl_losses[-50:]
        if not losses:
            self.rl_canvas.create_text(w / 2, h / 2, text="RL loss", fill="#ccc", font=("TkDefaultFont", 8))
            return
        max_loss = max(losses) or 1.0
        step = w / max(1, len(losses) - 1)
        points = []
        for i, val in enumerate(losses):
            x = i * step
            y = h - (val / max_loss) * (h - 10) - 5
            points.append((x, y))
        for i in range(1, len(points)):
            self.rl_canvas.create_line(points[i - 1][0], points[i - 1][1], points[i][0], points[i][1], fill="#ffb74d")
        self.rl_canvas.create_text(4, 8, text="RL loss", anchor="w", fill="#ccc", font=("TkDefaultFont", 8))

    def _rl_metrics_text(self) -> str:
        agents = self.world.rl_agents
        if not agents:
            return "RL agents: 0"
        avg_energy = sum(a.energy for a in agents) / len(agents)
        avg_hydration = sum(a.hydration for a in agents) / len(agents)
        avg_sleep = sum(a.sleep for a in agents) / len(agents)
        recent_loss = sum(self.world.rl_losses[-20:]) / max(1, len(self.world.rl_losses[-20:]))
        avg_audio = sum(sum(row) for row in self.world.sound_map) / (self.world.width * self.world.height)
        return (
            f"RL agents: {len(agents)}\n"
            f"Avg E/H/S: {avg_energy:.2f}/{avg_hydration:.2f}/{avg_sleep:.2f}\n"
            f"Loss(20): {recent_loss:.3f}\n"
            f"Avg audio: {avg_audio:.2f}"
        )

    def _draw_vision_cone(self, agent: RLHerbivore, fill: str, radius: int = 2) -> None:
        dx, dy = agent.heading
        if dx == 0 and dy == 0:
            dx, dy = 1, 0
        cx = (agent.x + 0.5) * self.cell_px
        cy = (agent.y + 0.5) * self.cell_px
        length = self.cell_px * (radius + 0.5)
        angle = math.atan2(dy, dx)
        spread = math.pi / 3  # 60 degrees
        p1 = (cx, cy)
        p2 = (
            cx + length * math.cos(angle - spread / 2),
            cy + length * math.sin(angle - spread / 2),
        )
        p3 = (
            cx + length * math.cos(angle + spread / 2),
            cy + length * math.sin(angle + spread / 2),
        )
        self.canvas.create_polygon(
            p1[0], p1[1], p2[0], p2[1], p3[0], p3[1], fill=fill, outline="", stipple="gray50"
        )


def main() -> None:
    root = tk.Tk()
    EcosystemApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
