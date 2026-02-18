"""
RECURSIVE FLOOR MECHANICS — Floors That Grow Their Own Buildings
================================================================

The insight: Every floor in a color building can undergo its own
4D collapse cycle. When load/complexity hits a threshold, the floor
doesn't just get bigger — it COLLAPSES into a higher-dimensional
version of itself, spawning new branches that need their own
Fibonacci-like support structure.

THE MILITARY EXAMPLE (Police Precinct, Defenders floor):

    Level 1 (1-star): Army
        Just ground forces. Simple.

    Level 2 (2-star): Army + Navy
        But the Navy needs its OWN Army support (marines).
        The original Army now also serves Navy support roles.
        Fibonacci: each new branch needs the previous branch.

    Level 3 (3-star): Army + Navy + Air Force
        Air Force needs Navy (carriers) and Army (bases) support.
        Navy's marines got their own air wing.
        Army got airborne divisions.
        Everyone upgraded, everyone expanded.

    Level 4 (4-star / COLLAPSE): Space Force
        All previous branches collapse into unified space ops.
        Off-world armies, navies, air forces.
        The STRUCTURE of levels 1-3 is now ONE UNIT within level 4.
        Then level 4 starts growing again from 1...

    Meanwhile: Detective Noir upstairs? Still level 1. Broom closet.
    Happy as a clam. Not every floor needs to grow.

THE EXPLORER EXAMPLE (Orange / Quantity Lab):

    Level 1: Cartographers (2D maps)
    Level 2: + Cave Explorers (underground) → Cartographers upgrade to 3D
    Level 3: + Ocean Scanners (deep sea) → Cartographers now do computer models
    Level 4 / COLLAPSE: Off-world exploration
        → Former cartographers now do climate science
        → Pushed DOWN but not squished — EXPANDED

KEY PRINCIPLES:
    1. Each floor has an independent star rating (level)
    2. Growth is triggered by load/complexity thresholds
    3. New branches need Fibonacci support from existing branches
    4. Existing branches UPGRADE (not shrink) when new ones arrive
    5. At level 4, everything collapses into next dimensional tier
    6. After collapse, the cycle restarts at the new tier
    7. Floors that don't need growth stay small — that's fine

Author: Jonathan Pelchat & Claude
Framework: Shovelcat Color Buildings + Recursive 4D Collapse
Date: 2026-02-18
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
from datetime import datetime

# ============================================================================
# CONSTANTS
# ============================================================================

PHI = (1 + math.sqrt(5)) / 2
PI = math.pi
COLLAPSE_THRESHOLD = 4  # Level at which a floor collapses to next tier


# ============================================================================
# DIMENSIONAL TIERS — What universe is this floor operating in?
# ============================================================================

class DimensionalTier(Enum):
    """
    Each collapse pushes a floor into a higher dimensional tier.
    The tier defines the SCOPE of what this floor can do.
    """
    LOCAL = (0, "Local", "Ground-level operations in immediate vicinity")
    REGIONAL = (1, "Regional", "Multi-area coordination and specialization")
    PLANETARY = (2, "Planetary", "Global-scale operations and systems")
    ORBITAL = (3, "Off-World", "Space-based operations, orbital infrastructure")
    DIMENSIONAL = (4, "Dimensional", "Cross-dimensional, theoretical operations")

    def __init__(self, tier_level: int, tier_name: str, description: str):
        self.tier_level = tier_level
        self.tier_name = tier_name
        self.description = description

    @property
    def next_tier(self) -> Optional['DimensionalTier']:
        """What tier comes after collapse?"""
        for t in DimensionalTier:
            if t.tier_level == self.tier_level + 1:
                return t
        return None  # Already at max tier


# ============================================================================
# BRANCH — A single specialty within a floor
# ============================================================================

@dataclass
class FloorBranch:
    """
    A specialty branch within a recursive floor.

    When the floor was level 1, this might have been the ONLY branch.
    As the floor grows, new branches appear, and THIS branch upgrades
    its capabilities to support the new arrivals.

    The branch doesn't shrink — it gets pushed down but EXPANDED.
    Mappers don't lose their jobs when cave explorers arrive.
    Mappers go from 2D → 3D → computer models → climate science.
    """
    branch_id: str
    name: str
    description: str

    # What level this branch was born at
    born_at_level: int = 1

    # Current capability tier within this branch
    # Upgrades each time a new branch is added to the floor
    capability_level: int = 1

    # The evolution of this branch's capabilities over time
    # Each entry: (floor_level_when_upgraded, old_capability, new_capability)
    evolution_history: List[Tuple[int, str, str]] = field(default_factory=list)

    # Current primary role
    primary_role: str = ""

    # Support roles this branch provides to OTHER branches
    # Key: branch_id it supports, Value: description of support
    support_roles: Dict[str, str] = field(default_factory=dict)

    # How many slots/personnel this branch provides
    slots: int = 1

    # Techniques this branch contributes to the floor
    techniques: List[str] = field(default_factory=list)

    def upgrade(self, new_level: int, new_capability: str,
                new_role: str = "", added_techniques: List[str] = None):
        """
        Upgrade this branch because the floor grew.

        This is the "pushed down but expanded" mechanic:
        The branch doesn't lose anything — it gains new capabilities
        and often gets a more sophisticated role.
        """
        old_capability = self.primary_role or self.description
        self.evolution_history.append(
            (new_level, old_capability, new_capability)
        )
        self.capability_level += 1
        self.primary_role = new_role or new_capability
        self.slots = int(self.slots * PHI)  # Golden ratio growth

        if added_techniques:
            self.techniques.extend(added_techniques)

    def add_support_role(self, supported_branch_id: str, support_desc: str):
        """This branch now also supports another branch."""
        self.support_roles[supported_branch_id] = support_desc

    def get_evolution_display(self) -> str:
        """Show how this branch evolved over time."""
        lines = [f"  {self.name} (born level {self.born_at_level}):"]
        if self.evolution_history:
            for level, old, new in self.evolution_history:
                lines.append(f"    L{level}: {old} → {new}")
        lines.append(f"    Current: {self.primary_role or self.description}")
        lines.append(f"    Slots: {self.slots} | Supports: {len(self.support_roles)} branches")
        return "\n".join(lines)


# ============================================================================
# RECURSIVE FLOOR — A floor that grows its own internal structure
# ============================================================================

@dataclass
class RecursiveFloor:
    """
    A floor within a color building that can recursively grow.

    Instead of being a flat, static layer, each floor has:
    - A star rating (level 1-4)
    - Multiple branches (specialties) that grow with each level
    - Fibonacci-like support dependencies between branches
    - A collapse mechanic that resets the cycle at a higher tier

    The floor undergoes its own 4D collapse cycle:
    Level 1: Single branch (1 specialty)
    Level 2: 2 branches (new + Fibonacci support from old)
    Level 3: 3 branches (new + support cascades)
    Level 4: COLLAPSE → next dimensional tier, cycle restarts

    The number of total operational units follows Fibonacci:
    L1: 1 (just the branch)
    L2: 1 + 1 = 2 (new branch + support copy from L1)
    L3: 2 + 1 = 3 (new branch + support copies cascade)
    L4: 3 + 2 = 5 → COLLAPSE (all 5 units become 1 unit in next tier)
    """
    floor_id: str
    name: str
    parent_building: str  # Which color building this floor belongs to
    depth_id: str  # ground, b1, b2, b3

    # ── Growth State ──
    star_level: int = 1  # Current star rating (1-4, collapses at 4)
    dimensional_tier: DimensionalTier = DimensionalTier.LOCAL
    total_collapses: int = 0  # How many times this floor has collapsed

    # ── Branches ──
    branches: Dict[str, FloorBranch] = field(default_factory=dict)
    branch_order: List[str] = field(default_factory=list)  # Order branches were added

    # ── Fibonacci Support Structure ──
    # Maps: (supporter_branch_id, supported_branch_id) → support_description
    support_links: Dict[Tuple[str, str], str] = field(default_factory=dict)

    # ── Load Tracking ──
    current_load: float = 0.0
    collapse_threshold: float = 100.0  # Load at which collapse triggers
    load_history: List[Tuple[datetime, float]] = field(default_factory=list)

    # ── Slot Tracking ──
    total_slots: int = 1  # Total personnel/capacity slots
    used_slots: int = 0

    # ── Collapse History ──
    collapse_history: List[Dict] = field(default_factory=list)

    # ── Statistics ──
    specimens_processed: int = 0
    escalations_out: int = 0

    @property
    def fibonacci_unit_count(self) -> int:
        """
        Total operational units following Fibonacci pattern.
        L1: 1, L2: 2, L3: 3, L4: 5 → collapse
        """
        fib = [1, 1, 2, 3, 5, 8, 13, 21]
        if self.star_level <= len(fib):
            return fib[self.star_level - 1]
        return fib[-1]

    @property
    def can_collapse(self) -> bool:
        """Is this floor ready to collapse to the next tier?"""
        return (self.star_level >= COLLAPSE_THRESHOLD and
                self.dimensional_tier.next_tier is not None)

    @property
    def is_dormant(self) -> bool:
        """Is this floor still at level 1 with minimal activity?"""
        return self.star_level == 1 and self.total_collapses == 0

    def add_initial_branch(self, branch_id: str, name: str,
                           description: str, role: str = "",
                           techniques: List[str] = None) -> FloorBranch:
        """Add the first branch to this floor (level 1 setup)."""
        branch = FloorBranch(
            branch_id=branch_id,
            name=name,
            description=description,
            born_at_level=1,
            capability_level=1,
            primary_role=role or description,
            techniques=techniques or [],
        )
        self.branches[branch_id] = branch
        self.branch_order.append(branch_id)
        return branch

    def grow(self, new_branch_id: str, new_branch_name: str,
             new_branch_desc: str, new_branch_role: str = "",
             new_techniques: List[str] = None,
             upgrade_map: Dict[str, Dict] = None) -> Dict:
        """
        Grow the floor by one star level, adding a new branch.

        This triggers:
        1. New branch appears at the new level
        2. ALL existing branches upgrade (pushed down, expanded)
        3. Fibonacci support links are created
        4. If hitting level 4: triggers collapse

        Args:
            new_branch_id: ID for the new branch
            new_branch_name: Display name
            new_branch_desc: What this branch does
            new_branch_role: Current role
            new_techniques: Techniques the new branch brings
            upgrade_map: Dict mapping existing branch_ids to their upgrade info:
                {branch_id: {
                    'new_capability': str,
                    'new_role': str,
                    'added_techniques': [str],
                    'support_desc': str  # How this branch supports the new one
                }}

        Returns:
            Growth report dict
        """
        old_level = self.star_level
        new_level = old_level + 1
        report = {
            'floor_id': self.floor_id,
            'old_level': old_level,
            'new_level': new_level,
            'tier': self.dimensional_tier.tier_name,
            'new_branch': new_branch_name,
            'upgrades': [],
            'support_links': [],
            'collapsed': False,
        }

        # ── 1. Create the new branch ──
        new_branch = FloorBranch(
            branch_id=new_branch_id,
            name=new_branch_name,
            description=new_branch_desc,
            born_at_level=new_level,
            capability_level=1,
            primary_role=new_branch_role or new_branch_desc,
            techniques=new_techniques or [],
        )
        self.branches[new_branch_id] = new_branch
        self.branch_order.append(new_branch_id)

        # ── 2. Upgrade existing branches ──
        if upgrade_map:
            for branch_id, upgrade_info in upgrade_map.items():
                branch = self.branches.get(branch_id)
                if not branch:
                    continue

                branch.upgrade(
                    new_level=new_level,
                    new_capability=upgrade_info.get('new_capability', ''),
                    new_role=upgrade_info.get('new_role', ''),
                    added_techniques=upgrade_info.get('added_techniques', []),
                )

                # Create support link from existing branch to new branch
                support_desc = upgrade_info.get('support_desc', '')
                if support_desc:
                    branch.add_support_role(new_branch_id, support_desc)
                    link_key = (branch_id, new_branch_id)
                    self.support_links[link_key] = support_desc
                    report['support_links'].append({
                        'from': branch_id,
                        'to': new_branch_id,
                        'support': support_desc,
                    })

                report['upgrades'].append({
                    'branch': branch_id,
                    'new_capability': upgrade_info.get('new_capability', ''),
                    'new_role': upgrade_info.get('new_role', ''),
                })

        # ── 3. Fibonacci support: new branch also needs support from
        #        the most recent previous branch ──
        if len(self.branch_order) >= 2:
            prev_branch_id = self.branch_order[-2]
            prev_branch = self.branches.get(prev_branch_id)
            if prev_branch:
                fib_support = f"{prev_branch.name} provides Fibonacci support to {new_branch_name}"
                prev_branch.add_support_role(new_branch_id, fib_support)
                self.support_links[(prev_branch_id, new_branch_id)] = fib_support

        # ── 4. Update level and slots ──
        self.star_level = new_level
        self.total_slots = sum(b.slots for b in self.branches.values())

        # ── 5. Check for collapse ──
        if self.can_collapse:
            collapse_report = self._collapse()
            report['collapsed'] = True
            report['collapse_report'] = collapse_report

        return report

    def _collapse(self) -> Dict:
        """
        Collapse this floor to the next dimensional tier.

        All current branches fold into a single unit at the new tier.
        The STRUCTURE of levels 1-4 becomes ONE BRANCH in the new cycle.
        Then the cycle restarts.

        This is the 4D collapse: 3 spatial dimensions + time
        The floor's entire growth history becomes a single "atom"
        at the next scale.
        """
        old_tier = self.dimensional_tier
        new_tier = self.dimensional_tier.next_tier

        if not new_tier:
            return {'error': 'Already at maximum dimensional tier'}

        # ── Record the collapse ──
        collapse_record = {
            'collapse_number': self.total_collapses + 1,
            'old_tier': old_tier.tier_name,
            'new_tier': new_tier.tier_name,
            'branches_folded': len(self.branches),
            'branch_names': [b.name for b in self.branches.values()],
            'total_slots_before': self.total_slots,
            'fibonacci_units_before': self.fibonacci_unit_count,
            'timestamp': datetime.now().isoformat(),
        }

        # ── Create the collapsed "seed" branch ──
        # Everything from the previous tier becomes one branch
        collapsed_branch_names = [b.name for b in self.branches.values()]
        seed_name = f"{new_tier.tier_name} {self.name}"
        seed_desc = (f"Collapsed from {old_tier.tier_name}: "
                     f"{', '.join(collapsed_branch_names)}")

        # Gather all techniques from all branches
        all_techniques = []
        for branch in self.branches.values():
            all_techniques.extend(branch.techniques)

        # ── Reset the floor at new tier ──
        self.branches.clear()
        self.branch_order.clear()
        self.support_links.clear()
        self.star_level = 1
        self.dimensional_tier = new_tier
        self.total_collapses += 1

        # Create the seed branch with inherited techniques
        seed_branch = self.add_initial_branch(
            branch_id=f"{self.floor_id}_seed_{new_tier.tier_level}",
            name=seed_name,
            description=seed_desc,
            role=f"{new_tier.tier_name}-scale {self.name}",
            techniques=all_techniques,
        )

        # The seed starts with more slots than a fresh branch
        # because it carries the collapsed structure within it
        seed_branch.slots = collapse_record['fibonacci_units_before']

        self.total_slots = seed_branch.slots
        self.collapse_history.append(collapse_record)

        return collapse_record

    def add_load(self, amount: float):
        """Add load to this floor. May trigger growth."""
        self.current_load += amount
        self.load_history.append((datetime.now(), self.current_load))

    def get_status(self) -> Dict:
        """Get complete floor status."""
        return {
            'floor_id': self.floor_id,
            'name': self.name,
            'parent_building': self.parent_building,
            'depth': self.depth_id,
            'star_level': self.star_level,
            'tier': self.dimensional_tier.tier_name,
            'tier_level': self.dimensional_tier.tier_level,
            'total_collapses': self.total_collapses,
            'branch_count': len(self.branches),
            'branches': {bid: {
                'name': b.name,
                'role': b.primary_role,
                'capability_level': b.capability_level,
                'slots': b.slots,
                'supports': len(b.support_roles),
                'techniques': len(b.techniques),
            } for bid, b in self.branches.items()},
            'support_links': len(self.support_links),
            'total_slots': self.total_slots,
            'fibonacci_units': self.fibonacci_unit_count,
            'current_load': self.current_load,
            'specimens_processed': self.specimens_processed,
        }

    def display(self, indent: int = 0) -> str:
        """Visual display of this floor's recursive structure."""
        pad = "  " * indent
        stars = "*" * self.star_level
        tier = self.dimensional_tier.tier_name

        lines = []
        lines.append(f"{pad}{'─' * 60}")
        lines.append(
            f"{pad}{self.name} [{stars}] "
            f"Tier: {tier} | "
            f"Branches: {len(self.branches)} | "
            f"Slots: {self.total_slots} | "
            f"Collapses: {self.total_collapses}"
        )

        for branch_id in self.branch_order:
            branch = self.branches.get(branch_id)
            if not branch:
                continue
            cap_stars = "*" * branch.capability_level
            lines.append(
                f"{pad}  [{cap_stars}] {branch.name}: {branch.primary_role}"
            )
            lines.append(
                f"{pad}       Slots: {branch.slots} | "
                f"Techniques: {len(branch.techniques)} | "
                f"Supports: {len(branch.support_roles)} branches"
            )
            for supported_id, support_desc in branch.support_roles.items():
                lines.append(f"{pad}       └─ supports {supported_id}: {support_desc}")

        if self.support_links:
            lines.append(f"{pad}  Fibonacci Support Web: {len(self.support_links)} links")

        return "\n".join(lines)


# ============================================================================
# RECURSIVE BUILDING — A color building with recursive floors
# ============================================================================

@dataclass
class RecursiveBuilding:
    """
    A color building where each floor can independently grow.

    Some floors might be at level 3 with complex branch structures
    while others sit happily at level 1 in their broom closets.

    The building tracks the aggregate complexity but each floor
    is autonomous in its growth cycle.
    """
    building_id: str
    color_name: str
    building_name: str
    question: str

    # The 4 recursive floors (keyed by depth_id)
    floors: Dict[str, RecursiveFloor] = field(default_factory=dict)

    # Building-level stats
    total_specimens: int = 0
    total_findings: int = 0

    def __post_init__(self):
        """Initialize with 4 recursive floors if not provided."""
        if not self.floors:
            floor_configs = [
                ("ground", "Ground Floor", "Internal Police"),
                ("b1", "B1", "Detectives"),
                ("b2", "B2", "Defenders"),
                ("b3", "B3", "Offensive Probes"),
            ]
            for depth_id, depth_name, division in floor_configs:
                floor = RecursiveFloor(
                    floor_id=f"{self.building_id}_{depth_id}",
                    name=f"{division}",
                    parent_building=self.building_id,
                    depth_id=depth_id,
                )
                self.floors[depth_id] = floor

    @property
    def total_star_power(self) -> int:
        """Sum of all floor star levels."""
        return sum(f.star_level for f in self.floors.values())

    @property
    def max_tier(self) -> DimensionalTier:
        """Highest dimensional tier reached by any floor."""
        max_t = DimensionalTier.LOCAL
        for floor in self.floors.values():
            if floor.dimensional_tier.tier_level > max_t.tier_level:
                max_t = floor.dimensional_tier
        return max_t

    @property
    def total_branches(self) -> int:
        """Total branches across all floors."""
        return sum(len(f.branches) for f in self.floors.values())

    @property
    def total_slots(self) -> int:
        """Total slots across all floors."""
        return sum(f.total_slots for f in self.floors.values())

    def get_floor(self, depth_id: str) -> Optional[RecursiveFloor]:
        return self.floors.get(depth_id)

    def display(self) -> str:
        """Full building display with all recursive floors."""
        lines = []
        stars_total = self.total_star_power
        max_tier = self.max_tier.tier_name

        lines.append(f"{'=' * 64}")
        lines.append(
            f"  {self.building_name} ({self.color_name.upper()})"
        )
        lines.append(f"  \"{self.question}\"")
        lines.append(
            f"  Total Stars: {stars_total} | "
            f"Max Tier: {max_tier} | "
            f"Branches: {self.total_branches} | "
            f"Slots: {self.total_slots}"
        )
        lines.append(f"{'=' * 64}")

        depth_order = ["ground", "b1", "b2", "b3"]
        for depth_id in depth_order:
            floor = self.floors.get(depth_id)
            if floor:
                lines.append(floor.display(indent=1))

        lines.append(f"{'─' * 64}")
        return "\n".join(lines)


# ============================================================================
# EXAMPLE: POLICE PRECINCT — Military Floor Growth
# ============================================================================

def build_military_floor_example() -> RecursiveFloor:
    """
    Demonstrate recursive floor growth using the military example.

    The Defenders floor (B2) of the Police Precinct:
    - Starts as just an Army (1 star)
    - Grows through Army + Navy, + Air Force
    - Collapses into Space Force
    """
    military = RecursiveFloor(
        floor_id="precinct_b2",
        name="Military",
        parent_building="bldg_infrared_police",
        depth_id="b2",
    )

    # ── Level 1: Just the Army ──
    military.add_initial_branch(
        branch_id="army",
        name="Army",
        description="Ground forces for territorial defense",
        role="Ground defense, perimeter security",
        techniques=["ground_patrol", "perimeter_defense", "checkpoint_ops"],
    )

    print("LEVEL 1: Army (1 star)")
    print(military.display(indent=1))
    print()

    # ── Level 2: Add Navy ──
    # Navy arrives, but needs Army support (marines)
    # Original Army upgrades from basic ground to combined ops
    growth_2 = military.grow(
        new_branch_id="navy",
        new_branch_name="Navy",
        new_branch_desc="Maritime defense and coastal operations",
        new_branch_role="Coastal defense, maritime patrol, amphibious ops",
        new_techniques=["coastal_patrol", "maritime_interdiction", "port_security"],
        upgrade_map={
            "army": {
                "new_capability": "Combined arms with maritime support",
                "new_role": "Ground defense + amphibious support (marines)",
                "added_techniques": ["amphibious_ops", "marine_deployment"],
                "support_desc": "Provides marine ground forces for naval operations",
            }
        },
    )

    print("LEVEL 2: Army + Navy (2 stars)")
    print(military.display(indent=1))
    print(f"  Growth report: {len(growth_2['upgrades'])} upgrades, "
          f"{len(growth_2['support_links'])} support links")
    print()

    # ── Level 3: Add Air Force ──
    # Air Force needs both Navy (carriers) and Army (airbases) support
    # Navy upgrades to include carrier ops
    # Army upgrades to include airbase defense + airborne divisions
    growth_3 = military.grow(
        new_branch_id="air_force",
        new_branch_name="Air Force",
        new_branch_desc="Aerial defense and air superiority",
        new_branch_role="Air defense, reconnaissance, strategic air ops",
        new_techniques=["air_patrol", "aerial_recon", "air_superiority", "strategic_bombing"],
        upgrade_map={
            "army": {
                "new_capability": "Joint operations with air and sea",
                "new_role": "Ground + marine + airborne divisions + airbase defense",
                "added_techniques": ["airborne_ops", "airbase_defense", "air_ground_coord"],
                "support_desc": "Provides airbases and ground-based air defense",
            },
            "navy": {
                "new_capability": "Blue water + carrier strike groups",
                "new_role": "Maritime + carrier ops + naval aviation",
                "added_techniques": ["carrier_ops", "naval_aviation", "at_sea_refuel"],
                "support_desc": "Provides carrier platforms for air operations",
            },
        },
    )

    print("LEVEL 3: Army + Navy + Air Force (3 stars)")
    print(military.display(indent=1))
    print(f"  Growth report: {len(growth_3['upgrades'])} upgrades, "
          f"{len(growth_3['support_links'])} support links")
    print()

    # ── Level 4: Add Space Force → COLLAPSE ──
    # Space Force triggers collapse: everything folds into orbital tier
    growth_4 = military.grow(
        new_branch_id="space_force",
        new_branch_name="Space Force",
        new_branch_desc="Space-based defense and orbital operations",
        new_branch_role="Orbital defense, satellite ops, space domain awareness",
        new_techniques=["orbital_patrol", "satellite_defense", "space_domain_awareness"],
        upgrade_map={
            "army": {
                "new_capability": "Full-spectrum ground to space",
                "new_role": "Planetary ground forces + space launch security",
                "added_techniques": ["launch_site_defense", "space_ground_coord"],
                "support_desc": "Provides launch site security and ground telemetry",
            },
            "navy": {
                "new_capability": "Sea to space logistics",
                "new_role": "Maritime + sea-launch platforms + recovery ops",
                "added_techniques": ["sea_launch", "capsule_recovery"],
                "support_desc": "Provides sea-launch and recovery platforms",
            },
            "air_force": {
                "new_capability": "Atmospheric to orbital transition",
                "new_role": "Air + high altitude + suborbital operations",
                "added_techniques": ["suborbital_ops", "high_altitude_recon"],
                "support_desc": "Provides atmospheric-to-orbital transition capability",
            },
        },
    )

    print("LEVEL 4: COLLAPSE → Off-World Tier!")
    print(f"  Collapsed: {growth_4.get('collapsed', False)}")
    if growth_4.get('collapse_report'):
        cr = growth_4['collapse_report']
        print(f"  Old tier: {cr['old_tier']} → New tier: {cr['new_tier']}")
        print(f"  Branches folded: {cr['branches_folded']}")
        print(f"  Branch names folded: {', '.join(cr['branch_names'])}")
        print(f"  Fibonacci units collapsed: {cr['fibonacci_units_before']}")
    print()
    print("After collapse (new cycle at Off-World tier):")
    print(military.display(indent=1))

    return military


# ============================================================================
# EXAMPLE: ORANGE BUILDING — Explorer Floor Growth
# ============================================================================

def build_explorer_floor_example() -> RecursiveFloor:
    """
    Demonstrate recursive floor growth using the Orange/Quantity explorer example.

    The Ground floor of the Orange (Quantity) building:
    - Starts as Cartographers (2D maps)
    - Grows through cave explorers, ocean scanners
    - Collapses into off-world exploration
    """
    explorers = RecursiveFloor(
        floor_id="orange_ground",
        name="Explorers",
        parent_building="bldg_orange",
        depth_id="ground",
    )

    # ── Level 1: Cartographers ──
    explorers.add_initial_branch(
        branch_id="cartographers",
        name="Cartographers",
        description="Map the territory, measure what exists",
        role="2D mapping, basic surveying, territory boundaries",
        techniques=["flat_mapping", "boundary_survey", "landmark_catalog"],
    )

    print("LEVEL 1: Cartographers (2D maps)")
    print(explorers.display(indent=1))
    print()

    # ── Level 2: Add Cave Explorers ──
    # Cartographers upgrade from 2D → 3D mapping
    growth_2 = explorers.grow(
        new_branch_id="cave_explorers",
        new_branch_name="Cave Explorers",
        new_branch_desc="Underground exploration and subterranean mapping",
        new_branch_role="Underground survey, cave system mapping, depth measurement",
        new_techniques=["cave_mapping", "depth_sounding", "subterranean_survey"],
        upgrade_map={
            "cartographers": {
                "new_capability": "3D topographic mapping",
                "new_role": "3D mapping, elevation models, terrain analysis",
                "added_techniques": ["elevation_modeling", "3d_terrain_mapping"],
                "support_desc": "Provides surface reference points for underground mapping",
            }
        },
    )

    print("LEVEL 2: + Cave Explorers (Cartographers → 3D)")
    print(explorers.display(indent=1))
    print()

    # ── Level 3: Add Ocean Scanners ──
    # Cartographers upgrade to computer models
    # Cave explorers upgrade to include underwater caves
    growth_3 = explorers.grow(
        new_branch_id="ocean_scanners",
        new_branch_name="Ocean Scanners",
        new_branch_desc="Deep sea exploration and bathymetric mapping",
        new_branch_role="Ocean floor mapping, current tracking, deep sea survey",
        new_techniques=["bathymetry", "sonar_mapping", "current_tracking", "deep_sea_probe"],
        upgrade_map={
            "cartographers": {
                "new_capability": "Computer modeling and simulation",
                "new_role": "Computer terrain models, fluid dynamics visualization",
                "added_techniques": ["computer_modeling", "fluid_sim", "data_visualization"],
                "support_desc": "Provides integrated land-sea terrain models",
            },
            "cave_explorers": {
                "new_capability": "Underground + underwater cave systems",
                "new_role": "Subterranean + underwater cave mapping, aquifer tracking",
                "added_techniques": ["underwater_cave_mapping", "aquifer_survey"],
                "support_desc": "Provides underground-to-ocean transition mapping",
            },
        },
    )

    print("LEVEL 3: + Ocean Scanners (Cartographers → Computer Models)")
    print(explorers.display(indent=1))
    print()

    # ── Level 4: Add Off-World Survey → COLLAPSE ──
    growth_4 = explorers.grow(
        new_branch_id="offworld_survey",
        new_branch_name="Off-World Survey",
        new_branch_desc="Planetary exploration and extraterrestrial mapping",
        new_branch_role="Planetary surface mapping, atmospheric analysis, remote sensing",
        new_techniques=["remote_sensing", "planetary_mapping", "atmospheric_analysis"],
        upgrade_map={
            "cartographers": {
                "new_capability": "Climate science and planetary modeling",
                "new_role": "Climate science, planetary weather models, global systems",
                "added_techniques": ["climate_modeling", "planetary_weather", "global_systems"],
                "support_desc": "Provides planetary-scale modeling frameworks",
            },
            "cave_explorers": {
                "new_capability": "Subsurface planetary geology",
                "new_role": "Planetary geology, lava tube mapping, resource detection",
                "added_techniques": ["planetary_geology", "lava_tube_survey", "resource_scan"],
                "support_desc": "Provides subsurface analysis for planetary bodies",
            },
            "ocean_scanners": {
                "new_capability": "Liquid body analysis (any planet)",
                "new_role": "Extraterrestrial ocean mapping, subsurface liquid detection",
                "added_techniques": ["exo_ocean_mapping", "subsurface_liquid_detect"],
                "support_desc": "Provides liquid-body detection and analysis",
            },
        },
    )

    print("LEVEL 4: COLLAPSE → Off-World Tier!")
    print(f"  Collapsed: {growth_4.get('collapsed', False)}")
    if growth_4.get('collapse_report'):
        cr = growth_4['collapse_report']
        print(f"  Old tier: {cr['old_tier']} → New tier: {cr['new_tier']}")
        print(f"  Branches folded: {cr['branches_folded']}")
        print(f"  Former cartographers became: climate science, planetary modeling")
    print()
    print("After collapse (new cycle at Regional tier):")
    print(explorers.display(indent=1))

    return explorers


# ============================================================================
# EXAMPLE: DETECTIVE NOIR — Broom Closet at Level 1
# ============================================================================

def build_detective_noir_example() -> RecursiveFloor:
    """
    Not every floor needs to grow.

    Detective Noir sits in his broom closet at level 1,
    chain-smoking and solving cold cases.
    The military is downstairs with space armies.
    He doesn't care. He's got his magnifying glass.
    """
    detective = RecursiveFloor(
        floor_id="precinct_b1",
        name="Detectives",
        parent_building="bldg_infrared_police",
        depth_id="b1",
    )

    detective.add_initial_branch(
        branch_id="detective_noir",
        name="Detective Noir",
        description="Cold case investigation, pattern recognition, gut instinct",
        role="Solves cases everyone else gave up on. One desk. One lamp. One cat.",
        techniques=["pattern_recognition", "cold_case_review", "gut_instinct",
                     "coffee_and_cigarettes"],
    )

    return detective


# ============================================================================
# FULL PRECINCT EXAMPLE — Mixed growth levels
# ============================================================================

def build_full_precinct_example() -> RecursiveBuilding:
    """
    Build the complete Police Precinct with mixed floor growth.

    Ground (Internal Police): Level 2 — Beat cops + Community outreach
    B1 (Detectives): Level 1 — Detective Noir in his broom closet
    B2 (Defenders/Military): Level 4 → Collapsed to Off-World
    B3 (Offensive Probes): Level 1 — Minimal, as designed

    This shows the key insight: different floors grow at different
    rates based on actual need. The military floor might be at
    Space Force level while the detective just needs his magnifying glass.
    """
    precinct = RecursiveBuilding(
        building_id="bldg_infrared_police",
        color_name="infrared",
        building_name="Police Precinct",
        question="Beyond visible. Sees what others can't.",
    )

    # ── Ground Floor: Beat Cops (Level 2) ──
    ground = precinct.get_floor("ground")
    ground.name = "Internal Police"
    ground.add_initial_branch(
        branch_id="beat_cops",
        name="Beat Cops",
        description="Basic patrol and rule enforcement",
        role="Street patrol, basic checks, first response",
        techniques=["basic_check", "rate_limit", "content_filter"],
    )
    # Grew once: added community outreach
    ground.grow(
        new_branch_id="community_outreach",
        new_branch_name="Community Outreach",
        new_branch_desc="Trust building, education, prevention",
        new_branch_role="User education, trust building, prevention programs",
        new_techniques=["user_education", "trust_assessment", "prevention_program"],
        upgrade_map={
            "beat_cops": {
                "new_capability": "Community-informed policing",
                "new_role": "Patrol + community intelligence + trust-based enforcement",
                "added_techniques": ["community_intel", "trust_based_enforcement"],
                "support_desc": "Provides street-level intelligence for outreach targeting",
            }
        },
    )

    # ── B1: Detectives (Level 1) — Broom closet ──
    b1 = precinct.get_floor("b1")
    b1.name = "Detectives"
    b1.add_initial_branch(
        branch_id="detective_noir",
        name="Detective Noir",
        description="Cold case investigation, pattern recognition",
        role="One desk. One lamp. One cat. Solves what others can't.",
        techniques=["pattern_recognition", "cold_case_review", "gut_instinct"],
    )

    # ── B2: Military (run the full growth cycle) ──
    b2 = precinct.get_floor("b2")
    b2.name = "Military"
    b2.add_initial_branch(
        branch_id="army",
        name="Army",
        description="Ground forces for active defense",
        role="Ground defense, perimeter security",
        techniques=["ground_patrol", "perimeter_defense"],
    )

    b2.grow(
        new_branch_id="navy",
        new_branch_name="Navy",
        new_branch_desc="Maritime defense",
        new_branch_role="Coastal defense, maritime patrol",
        new_techniques=["coastal_patrol", "maritime_interdiction"],
        upgrade_map={
            "army": {
                "new_capability": "Combined arms",
                "new_role": "Ground + amphibious (marines)",
                "added_techniques": ["amphibious_ops"],
                "support_desc": "Marine ground forces for naval ops",
            }
        },
    )

    b2.grow(
        new_branch_id="air_force",
        new_branch_name="Air Force",
        new_branch_desc="Aerial defense",
        new_branch_role="Air defense, aerial recon",
        new_techniques=["air_patrol", "aerial_recon"],
        upgrade_map={
            "army": {
                "new_capability": "Joint ground-air ops",
                "new_role": "Ground + marine + airborne + airbase defense",
                "added_techniques": ["airborne_ops", "airbase_defense"],
                "support_desc": "Airbases and ground air defense",
            },
            "navy": {
                "new_capability": "Carrier strike groups",
                "new_role": "Maritime + carrier ops",
                "added_techniques": ["carrier_ops"],
                "support_desc": "Carrier platforms for air ops",
            },
        },
    )

    b2.grow(
        new_branch_id="space_force",
        new_branch_name="Space Force",
        new_branch_desc="Space defense",
        new_branch_role="Orbital defense, satellite ops",
        new_techniques=["orbital_patrol", "satellite_defense"],
        upgrade_map={
            "army": {
                "new_capability": "Ground to space",
                "new_role": "Planetary ground + launch security",
                "added_techniques": ["launch_security"],
                "support_desc": "Launch site security",
            },
            "navy": {
                "new_capability": "Sea to space",
                "new_role": "Maritime + sea-launch",
                "added_techniques": ["sea_launch"],
                "support_desc": "Sea-launch platforms",
            },
            "air_force": {
                "new_capability": "Atmo to orbital",
                "new_role": "Air + suborbital ops",
                "added_techniques": ["suborbital_ops"],
                "support_desc": "Atmospheric-to-orbital transition",
            },
        },
    )

    # ── B3: Offensive Probes (Level 1) — Deliberately minimal ──
    b3 = precinct.get_floor("b3")
    b3.name = "Offensive Probes"
    b3.add_initial_branch(
        branch_id="trace_unit",
        name="Trace Unit",
        description="Outbound source identification (verified attacks only)",
        role="IP trace, WHOIS, DNS — the thin sliver at 3→pi",
        techniques=["ip_trace", "whois_lookup", "dns_analysis"],
    )

    return precinct


# ============================================================================
# DEMO: Show everything
# ============================================================================

def demo_recursive_floors():
    """Full demonstration of recursive floor mechanics."""

    print("=" * 72)
    print("  RECURSIVE FLOOR MECHANICS")
    print("  Floors That Grow Their Own Buildings")
    print("=" * 72)

    print("""
  THE CORE INSIGHT:
  ─────────────────
  Every floor in a color building can undergo its own 4D collapse cycle.
  When load/complexity hits a threshold, the floor doesn't just expand —
  it COLLAPSES into a higher-dimensional version of itself.

  New branches need Fibonacci support from existing branches.
  Existing branches get pushed down but EXPANDED, not squished.
  At level 4, everything collapses to the next dimensional tier.
  Then the cycle restarts.

  Not every floor needs to grow. Some are happy in their broom closets.
""")

    # ── Military Example ──
    print("\n" + "=" * 72)
    print("  EXAMPLE 1: Military Floor (Police Precinct B2)")
    print("=" * 72)
    print()
    military = build_military_floor_example()

    # ── Explorer Example ──
    print("\n" + "=" * 72)
    print("  EXAMPLE 2: Explorer Floor (Orange Building Ground)")
    print("=" * 72)
    print()
    explorers = build_explorer_floor_example()

    # ── Detective Noir ──
    print("\n" + "=" * 72)
    print("  EXAMPLE 3: Detective Noir (Level 1 Forever)")
    print("=" * 72)
    detective = build_detective_noir_example()
    print()
    print(detective.display(indent=1))
    print()
    print("  ^ That's it. That's the whole floor.")
    print("  One detective. One broom closet. One cat.")
    print("  The military downstairs has SPACE ARMIES.")
    print("  He doesn't care.")
    print()

    # ── Full Precinct ──
    print("\n" + "=" * 72)
    print("  FULL PRECINCT: Mixed Growth Levels")
    print("=" * 72)
    precinct = build_full_precinct_example()
    print()
    print(precinct.display())

    # ── The Growth Pattern ──
    print("\n" + "=" * 72)
    print("  THE GROWTH PATTERN")
    print("=" * 72)

    print(f"""
  Floor Growth follows Fibonacci support structure:

  Level 1: [A]                    1 branch, 1 unit
            A is alone.

  Level 2: [A*] → [B]            2 branches, 2 units
            B arrives. A upgrades and supports B.
            Fibonacci: A provides support army for B.

  Level 3: [A**] → [B*] → [C]   3 branches, 3 units
            C arrives. A and B both upgrade.
            A supports B and C. B supports C.
            Fibonacci: each new branch needs previous.

  Level 4: [A***]→[B**]→[C*]→[D] = COLLAPSE → [SEED] at next tier
            D arrives. Everything folds.
            5 Fibonacci units → 1 seed at higher dimension.
            Cycle restarts with the seed carrying all techniques.

  Meanwhile in the broom closet:

  Level 1: [Detective Noir]       1 branch, 1 unit, forever
            He's fine.

  Dimensional Tiers After Collapse:
    Local → Regional → Planetary → Off-World → Dimensional
    Each collapse pushes to next tier.
    Each tier restart inherits ALL previous techniques.
""")

    # ── Cartographer Evolution ──
    print("=" * 72)
    print("  PUSHED DOWN BUT EXPANDED (Cartographer Evolution)")
    print("=" * 72)

    print(f"""
  What happens to the FIRST branch as the floor grows:

    Level 1: Cartographers
             → 2D mapping, basic surveying, territory boundaries

    Level 2: Cartographers (upgraded)
             → 3D mapping, elevation models, terrain analysis
             + supports Cave Explorers with surface reference points

    Level 3: Cartographers (upgraded again)
             → Computer modeling, fluid dynamics, data visualization
             + supports Cave Explorers AND Ocean Scanners
             + integrated land-sea terrain models

    Level 4: COLLAPSE
             → Climate science, planetary weather, global systems
             + all previous techniques PRESERVED in the seed
             → What started as 2D maps became CLIMATE SCIENCE

  They weren't replaced. They weren't squished.
  They were pushed down and EXPANDED.
  The foundation got deeper, not narrower.
""")

    return {
        'military': military,
        'explorers': explorers,
        'detective': detective,
        'precinct': precinct,
    }


if __name__ == "__main__":
    results = demo_recursive_floors()
