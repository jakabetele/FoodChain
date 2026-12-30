# FoodChain v2 — From-Scratch Architecture & Simulation Design Guide

This document re-architects **FoodChain** from first principles across all nine simulation layers. Every section evaluates concrete design **Options** (with **Pros** and **Cons**) and identifies a **Best Solution** engineered to compose cleanly into one cohesive, high-performance, RL-ready ecosystem simulator.

```mermaid
flowchart TD
    CFG["YAML + Pydantic Config"] --> INIT["Precomputation Layer"]
    INIT --> MAP["Multi-Channel Terrain Tensors"]
    INIT --> MOB["Mobility, SDF & Water Flow Fields"]
    INIT --> POP["SoA Population Tensors + Genomes"]

    subgraph LOOP["Per-Epoch Simulation Loop (SoA Vectorized / GPU)"]
        SENSE["1. Spatial Hash + Sensory Observations"] --> POLICY["2. Policy Layer (Utility / NeuroEvo / MARL)"]
        POLICY --> MOVE["3. Continuous Sub-Stepped Motion"]
        MOVE --> INTER["4. Propose-Resolve Predation, Mating & Contests"]
        INTER --> CONSUME["5. Proportional Grazing & Shore Drinking"]
        CONSUME --> ECO["6. Logistic Regrowth, Aging & Genetic Births"]
    end

    MAP --> LOOP
    MOB --> LOOP
    POP --> LOOP

    ECO --> REPLAY["Compact Replay Stream (NPZ / Parquet)"]
    ECO --> VIZ["Direct Pixel Framebuffer -> Async FFmpeg Pipe"]
    VIZ --> VIDEO["MP4 / GIF Video"]
```

---

## 1. Animal Characteristics

A major limitation of v01 is mixing static species rules, individual genetics, and dynamic runtime state in one flat structure—and conflating **vision** with **attack range** (letting a lion kill prey 15 tiles away without chasing it).

### Recommended Characteristic Taxonomy

Split every animal into three clean layers:

| Layer | Category | Key Characteristics | Purpose |
|---|---|---|---|
| **Species Profile** *(immutable per species)* | Ecology & Affinities | `diet_weights` (prey/plant types), `terrain_speed_affinities`, `terrain_energy_affinities`, `trophic_guild`, `color` | Defines ecological niche & visual identity |
| **Individual Genome** *(heritable, mutated at birth)* | Physiology & Lifecycle | `body_mass`, `lifespan_scale`, `maturity_age`, `senescence_age`, `litter_size_mean`, `breeding_cooldown` | Drives life-history strategy ($r$- vs. $K$-selection) |
| | Locomotion & Senses | `base_speed`, `turn_agility`, `vision_range`, `attack_range`, `stealth`, `escape_agility` | Decouples detection/chase from contact combat |
| | Social & Combat | `base_combat_power`, `gregariousness` (`[-1, +1]`), `territory_radius`, `risk_tolerance`, `parental_investment` | Enables herds, packs, territoriality, & trade-offs |
| **Dynamic State** *(updated every turn)* | Vitals & Kinematics | `x`, `y`, `heading`, `energy`, `hydration`, `health`, `age`, `sex`, `cooldown_timer`, `alive` | Tracks live physiology & continuous motion |
| | Life History | `experience` (hunts/escapes survived), `offspring_count`, `last_event_flags` | Feeds combat modifiers & analytics |

> [!IMPORTANT]
> **Three high-leverage additions over v01:**
> 1. **Separate `vision_range` from `attack_range`**: Predators *detect* prey at 15–30 cells, *pursue* over multiple turns, and *attack* only at contact (`1–2` cells).
> 2. **Add `basal_metabolic_rate` & `hydration`**: Prevents motionless animals from surviving indefinitely and makes water bodies ecologically meaningful.
> 3. **Add `breeding_cooldown` & `parental_investment`**: Prevents rabbit populations from exploding geometrically every single turn while conserving ecosystem energy.

### Options Analysis

| Option | Description | Pros | Cons |
|---|---|---|---|
| **A. Flat v01 Trait Bag** | 12–15 flat species parameters, no genome or hydration | Simple YAML; quick to debug | No chase dynamics, no evolution, easy to exploit (infinite idle survival, instant population booms) |
| **B. Full Biophysical Digital Twin** | 40+ physiological variables (body temp, fat/glycogen pools, hormones, pathogens, weather stress) | High biological fidelity | Massive parameter-tuning burden; fragile equilibria; heavy memory footprint |
| **C. Composable 3-Tier Model** *(Recommended)* | Separate `SpeciesProfile` + compact `Genome` (~12–16 evolvable traits) + `DynamicState` (~10 vitals/kinematics) | Cleanly separates rules, genetics, and state; balances realism and tunability; maps 1:1 to SoA tensors | Requires disciplined biophysical trade-offs (see Section 7) |

### Best Solution
**Option C (Composable 3-Tier Model)**. Anchor physiology around `body_mass` (which scales energy capacity, basal metabolism, and nutrition value), decouple `vision_range` from `attack_range`, include `hydration` and `breeding_cooldown`, and store `Genome` and `DynamicState` separately so genetics and neural policies plug in cleanly.

---

## 2. Number System for the Characteristics

Mixing arbitrary scales (e.g., capping both a rabbit's and a lion's energy at `1.0` while using Gaussian variance for positive counts) creates broken energy accounting and negative-value edge cases. Organize every parameter into **three strict numeric classes** plus **proper probability distributions**.

### Numeric Universe Classification

1. **Class I — Normalized Ratios, Probabilities & Bipolar Weights (`[0, 1]` and `[-1, +1]`)**
   - *Use for*: Probabilities (`conception_prob`, `mutation_rate`), efficiencies (`digestion_efficiency`, `stealth`), terrain multipliers (`mobility_factor ∈ [0, 1]`), normalized fullness ratios exposed to decisions (`energy_ratio = E / E_max`, `hydration_ratio = H / H_max`), and bipolar social traits (`gregariousness ∈ [-1, +1]`).
   - *Distribution*: **Beta($\alpha, \beta$)** (naturally bounded on `[0, 1]`, never needs ugly hard clipping).
2. **Class II — World- & Scale-Coupled Bounded Quantities**
   - *Use for*: Spatial radii (`attack_range`, `mating_range`, `vision_range`, `territory_radius`), `base_speed` (cells/turn), and initial spawn populations.
   - *Critical Design Rule*: Keep movement and vision in **physical world units (cells)** rather than `% of map width`, so resizing a map from `500×500` to `2000×2000` represents a **4× larger habitat**, not 4× faster teleporting animals. Express **initial spawns** as optional **density per 10,000 passable cells** so scenarios scale cleanly across maps of any size.
3. **Class III — Open-Ended Positive Physical Quantities (`(0, +∞)` or $\mathbb{Z}_{\ge 0}$)**
   - *Use for*: Time & counts (`age`, `lifespan`, `maturity_age`, `breeding_cooldown`, `litter_size`, `experience`), conserved pools & fluxes (`body_mass`, `energy_capacity`, `basal_metabolic_rate`, `move_energy_per_cell`, `nutrition_value`, `water_capacity`), and strength ratings (`combat_power`).
   - *Distributions*:
     - Continuous positive traits (`lifespan`, `speed`, `combat_power`): **Log-Normal** or **Gamma** (strictly $> 0$, realistic right-skewed tail—fixes v01's negative Gaussian bug).
     - Discrete counts (`litter_size`): **Poisson** or **Negative Binomial** (strictly $\ge 0$ integers).
     - Comparing open-ended ratings (e.g., `combat_power`): map differences to `[0, 1]` win probabilities via a **logistic sigmoid**:
       $$p(\text{win}) = \frac{1}{1 + \exp\bigl(-\beta \cdot (P_A - P_B) / \bar{P}\bigr)}$$

### Options Analysis

| Option | Description | Pros | Cons |
|---|---|---|---|
| **A. Pure `[0, 1]` Normalized Universe** | Every trait and energy pool clamped to `[0, 1]` | Directly ML/NN-ready; no unit conversions | Violates conservation of energy (a zebra and a rabbit cannot share arbitrary `1.0` capacity realistically); hard to express trophic biomass ratios (10:1 rule) |
| **B. Strict SI Physical Units** | kg, kilojoules, meters, seconds everywhere | Scientifically exact; textbook equations | Painful to hand-tune YAML; requires unit-scaling layers before feeding ML policies |
| **C. Dual-Layer Hybrid System** *(Recommended)* | Open-ended physical Energy Units (EU), Hydration Units (HU), turns, & cells for simulation physics; `[0, 1]` ratios exposed to policies & probabilities | Enforces true conservation of energy across trophic levels, eliminates negative-sample bugs via proper distributions, and gives neural policies clean `[0, 1]` inputs | Requires storing `max_energy` alongside `energy` |

### Best Solution
**Option C (Dual-Layer Hybrid System)**. Conserve physical pools (`energy`, `nutrition`, `hydration`, `time`, `counts`) in open-ended positive units (`EU`, `HU`, turns, cells), sample with Log-Normal / Poisson / Beta distributions instead of raw Gaussians, and expose normalized `[0, 1]` ratios (`energy / max_energy`, `hydration / max_hydration`) to all behavioral/AI decision layers.

---

## 3. Intra-Species Interaction

Moving beyond v01's solitary spontaneous breeding unlocks realistic population dynamics, spatial clustering, and emergent ecological phenomena (herds, hunting packs, territorial spacing, and the Allee extinction effect).

### Core Mechanisms

1. **Pair-Encounter Sexual Reproduction**
   - Triggered when an eligible mature **female** and **male** (both off `breeding_cooldown`, with `energy_ratio >= min_breed_energy` and `hydration_ratio >= min_breed_hydration`) come within `mating_range`.
   - **Mate Choice**: Among candidates within `mating_range`, select probabilistically weighted by fitness (e.g., `energy_ratio * health * combat_power`), enabling genuine **sexual selection**.
   - **Energy Conservation**: Total newborn energy is transferred directly from the mother's `energy` pool (`mother.energy -= n * offspring_init_energy * overhead_factor`), preventing infinite energy creation.
2. **Emergent Social Forces (Herding, Packs & Territoriality)**
   - Governed by a single bipolar trait `gregariousness ∈ [-1, +1]` acting over local conspecifics within `social_radius`:
     - **Herding / Pack (`> 0`)**: Generates mild cohesion + heading alignment (Reynolds Boids). Herbivore herds gain **shared vigilance** (wider effective predator alert) and **predation dilution**; predator packs gain a diminishing-returns **pack combat multiplier** when attacking large prey.
     - **Territorial / Solitary (`< 0`)**: Generates spatial repulsion from conspecifics. When two territorial rivals overlap within `contest_range` while hungry or competing for a mate, resolve a **non-lethal dominance contest** (stamina cost + loser flees opposite vector; fatal only if critically depleted).
3. **Natural Density Regulation**
   - Crowding automatically depletes local grass and water access, pushing herds to migrate, while sparse populations experience lower mate-encounter rates (**Allee effect**).

### Options Analysis

| Option | Description | Pros | Cons |
|---|---|---|---|
| **A. Solo Threshold Breeding (v01 + cooldown)** | Females reproduce independently when mature & energized | $O(N)$ speed; zero spatial matching | No Allee effect, no sexual selection, no herds/packs, unrealistic solitary recovery from 1 survivor |
| **B. Stateful Pack / Herd Entity Manager** | Explicit `Herd` / `Pack` objects tracking membership, alphas, and kinship trees | Rich storytelling and explicit leader-follower behavior | Complex lifecycle bugs (splits, merges, deaths); breaks SIMD/GPU vectorization |
| **C. Local Spatial Field + Pair-Encounter Model** *(Recommended)* | Stateless local-neighbor aggregation for herding/territoriality + pair-encounter mating with fitness weighting and conserved parental energy | Produces herds, packs, vigilance, territoriality, Allee effect, and sexual selection with **zero** persistent group objects; fully parallelizable | Slightly more compute per turn for local spatial neighbor scan (already needed for hunting anyway!) |

### Best Solution
**Option C (Local Spatial Field + Pair-Encounter Model)**. Because the simulation already performs a spatial neighborhood query every turn, deriving herding cohesion, pack support count, territorial repulsion, and sexual pair-encounters from the same neighbor loop gives rich emergent social ecology at almost zero extra complexity and stays 100% vectorizable.

---

## 4. Inter-Species Interaction

### Interaction Matrix (Beyond Binary Food Webs)

Replace v01's binary `food_web` list with a typed, weighted **Species Interaction Matrix** supporting:
- **`PREDATION`**: Predator hunts prey (with species-specific `handling_efficiency`).
- **`COMPETITION`**: Overlapping trophic competitors (e.g., lion vs. cheetah or hyena) trigger **Hawk-Dove territorial / kleptoparasitic contests**: the weaker competitor evaluates the perceived strength ratio first and usually **retreats** at low cost rather than fighting to the death; closely matched rivals clash for territory or a fresh carcass.
- **`NEUTRAL`**: Ignored during interaction resolution.

### Two-Stage Hunting & Multi-Factor Combat Model

1. **Stage 1 — Detection & Pursuit/Flight (Across Turns)**:
   - Detection probability within `vision_range` is modulated by prey `stealth` and terrain `cover`.
   - Predator steers to intercept; prey steers to flee using escape agility and terrain advantages.
2. **Stage 2 — Contact Engagement (`distance <= attack_range`)**:
   - Compute each combatant's **Effective Power** $P_{\text{eff}}$ from interpretable, bounded biological factors:

$$P_{\text{eff}} = P_{\text{base}} \cdot f_{\text{age}}(\text{age}) \cdot f_{\text{vitality}}(e, h) \cdot f_{\text{exp}}(\text{exp}) \cdot f_{\text{terrain}}(m) \cdot f_{\text{group}}(n_{\text{allies}})$$

| Factor | Mathematical Form | Ecological Meaning |
|---|---|---|
| **Maturity / Age** $f_{\text{age}}$ | Piecewise trapezoid: `0.3 → 1.0` (juvenile), `1.0` (prime), `1.0 → 0.5` (senescent) | Young and elderly animals are vulnerable targets (realistic culling!) |
| **Energy & Hydration** $f_{\text{vitality}}$ | $0.3 + 0.7 \cdot \sqrt{e_{\text{ratio}} \cdot h_{\text{ratio}}}$ | Starving or dehydrated combatants suffer severe performance penalties |
| **Experience** $f_{\text{exp}}$ | $1 + \alpha \cdot \frac{\text{exp}}{\text{exp} + K}$ (e.g., $\alpha = 0.35$, $K = 10$) | Surviving hunts/fights grants diminishing-returns mastery (capped, no super-gods) |
| **Terrain Advantage** $f_{\text{terrain}}$ | $0.5 + 0.5 \cdot m_{\text{species}}(x, y)$ | Animals fighting on preferred terrain outperform rivals bogged down in water/mud |
| **Pack / Herd Allies** $f_{\text{group}}$ | $1 + \gamma \cdot \ln(1 + n_{\text{allies}})$ | Cooperative species gain sublinear group strength when allies are within support range |

   - **Outcome Resolution**: Draw winner using the logistic win probability $p(A \text{ wins}) = \sigma\bigl(\beta (P_A - P_B) / (P_A + P_B)\bigr)$.
   - **Proportional Cost & Carcasses**: Energy/health damage scales with fight closeness $1 - |p - 0.5| \cdot 2$ (lopsided hunts are cheap; tight fights are costly). Unconsumed prey energy above the predator's stomach capacity drops onto a decaying `carcass` map layer, inviting competitors and scavengers.

### Options Analysis

| Option | Description | Pros | Cons |
|---|---|---|---|
| **A. Instantaneous Ranged Duel (v01)** | Immediate Gaussian roll whenever `dist <= feed_range` | Minimal code; fast | No pursuit/flee; ignores maturity, experience, energy, terrain, or group effects |
| **B. Multi-Turn State-Machine Combat** | Explicit states (`stalking`, `chasing`, `grappling`, `bleeding`, `guarding_kill`) | Cinematic tactical detail | Heavy branching logic; difficult to maintain and very slow on SIMD/GPU |
| **C. Two-Stage Steering + Multiplicative Logistic Contest** *(Recommended)* | Steering handles chase/evasion across turns; contact resolves a branch-light multiplicative power formula + Hawk-Dove competitor intimidation | Realistic ecological outcomes (juvenile/senescent predation, veteran advantage, pack hunting, carcass competition) with pure arithmetic | Requires tuning scaling constants ($\alpha, \beta, \gamma$) via sensitivity sweeps |

### Best Solution
**Option C (Two-Stage Steering + Multiplicative Logistic Contest)**. It captures maturity, experience, vitality, terrain, and social group effects cleanly through bounded multiplicative modifiers and logistic probabilities without branch-heavy combat state machines.

---

## 5. Map Attributes

Rather than treating terrain as a single lookup label, model the environment as **aligned 2D raster channels** (`float32[H, W]`) initialized from a PNG RGB palette (or procedural noise generator) + YAML terrain definitions.

### Recommended Terrain Elements & Channel Effects

| Terrain | Food (`max_biomass`, `regen`) | Water (`drinkable`) | Mobility (`base_speed`, `energy_mult`) | Stealth (`cover`) | Role in Ecosystem |
|---|---|---|---|---|---|
| **Grassland** | High (`1.0`), moderate logistic regrowth | `0` | Fast (`1.0`), low effort (`1.0×`) | Low (`0.1`) | Primary grazing plain; open chases |
| **Shrub / Forest** | Medium (`0.6`), slow regrowth | `0` | Moderate (`0.75`), effort (`1.3×`) | High (`0.7`) | Ambush cover for predators & shelter for prey |
| **Shallow Water** | None (`0.0`) | Direct + adjacent shore | Slow terrestrial (`0.3`), high effort (`2.5×`); fast aquatic (`1.0`) | Low (`0.0`) | Hydration hotspot & natural slowing barrier |
| **Deep Water** | None (`0.0`) | Adjacent shore only | Impassable terrestrial (`0.0`); fast aquatic (`1.0`) | Low (`0.0`) | Geographic barrier splitting populations |
| **Rock / Mountain** | None (`0.0`) | `0` | Impassable (`0.0`) for lowland species; slow (`0.35`) for alpine species | Medium (`0.4`) | Natural corridors, choke points, and refuge |
| **Arid / Sand** *(optional)* | Very low (`0.1`) | `0` | Normal (`0.9`), high hydration drain (`1.8×`) | Low (`0.0`) | Migration cost & desert barrier |

### Two Crucial Ecological Mechanics

1. **Logistic Vegetation Regrowth** (replaces v01's linear `+0.01`):
   $$B_{t+1} = B_t + r \cdot B_t \cdot \left(1 - \frac{B_t}{K}\right) + \epsilon_{\text{seed}}$$
   Heavily overgrazed cells recover **slowly** (the tiny seed-dispersal term $\epsilon_{\text{seed}}$ prevents permanent deadlocks), forcing herds to migrate across the map in realistic grazing waves rather than camping in one spot.
2. **Shore-Dilated Drinkable Mask**:
   Precompute a binary `drinkable_mask` where any passable cell **adjacent (within 1–2 cells) to water** lets animals drink without stepping into slow/impassable water tiles.

### Options Analysis

| Option | Description | Pros | Cons |
|---|---|---|---|
| **A. Discrete Type Grid + Linear Regrowth (v01)** | Single `int` grid + flat `nutrition` array | Very low RAM; simple | Linear regrowth causes unrealistic static grazing; animals must wade into water to drink |
| **B. Full Climate & Hydrology CA** | Simulated rainfall, groundwater flow, evaporation, seasonal temperature | Deep environmental dynamics | Heavy compute overhead; obscures core predator-prey dynamics |
| **C. Multi-Channel Raster Layers + Logistic Regrowth & Shore Mask** *(Recommended)* | 6–7 contiguous `float32[H, W]` grids initialized from PNG/procedural YAML, with logistic regrowth & precomputed drinkable shore | Vectorized single-pass updates (`< 0.5 ms` on 500×500); rich ecological bottlenecks (water holes, cover, grazing waves); zero extra runtime complexity | Slightly more YAML configuration per terrain type |

### Best Solution
**Option C (Multi-Channel Raster Layers + Logistic Regrowth & Shore Mask)**. It delivers emergent water-hole ambushes, forest cover, and migrating herds using fast vectorized 2D NumPy/GPU array updates.

---

## 6. Map-Mobility & Precomputation Strategy

### Should You Precompute a Mobility Map for the Entire Simulation Universe?

**Yes—but precompute compact *per-species scalar/vector fields*, NOT a brute-force reachability table!**

Why the distinction matters on a `500×500` map with $S = 5$ species:
- **Naive Reachability Lookup Table** (all valid destination offsets within radius $R = 20$ for every `(species, y, x)`):
  $5 \times 250{,}000 \times 1{,}250 \times 4\text{ B} \approx \mathbf{6.25\text{ GB}}$ RAM—terrible cache locality, and breaks whenever speed changes dynamically with energy, age, or AI throttle!
- **Precomputed Per-Species Mobility & Navigation Fields** (computed **once** at simulation startup in `< 50 ms`):
  1. `speed_mult[S, H, W]` (`float32`): Effective speed multiplier for species $s$ on cell $(y, x)$ (`0.0` = impassable).
  2. `energy_mult[S, H, W]` (`float32`): Energy burn multiplier per unit distance on cell $(y, x)$.
  3. **Obstacle Signed Distance Field (SDF) + Unit Gradient** `obs_dist[S, H, W]`, `obs_grad_xy[S, H, W, 2]`: Computed via Euclidean Distance Transform (`scipy.ndimage.distance_transform_edt` or multi-source BFS). Tells every animal in **$O(1)$ time** how close it is to rock/deep-water walls and the exact normal vector to slide cleanly around them—**completely eliminating v01's 72-angle rejection loop!**
  4. **Geodesic Water Flow Field** `water_dist[S, H, W]`, `water_dir_xy[S, H, W, 2]`: Computed via multi-source Dijkstra/BFS from all `drinkable_mask` cells over passable cells for each species. Gives every thirsty animal an **$O(1)$ shortest-path steering vector around mountains** to the nearest water source!

**Total memory for all four precomputed fields** at `500×500`, $S = 5$: **~35 MB**—fits comfortably inside CPU L3 cache / GPU VRAM!

### Movement Execution Strategy

Use **continuous floating-point coordinates `(x, y)`** with **clamped micro-steps** (sub-step size $\le 1.0\text{ cell}$):
- If an animal's turn budget is `6.4` cells, execute 7 tiny vectorized sub-steps (or simply scale turn duration $\Delta t$ so typical `speed <= 2` cells/turn!).
- Each step checks `speed_mult[s, int(ny), int(nx)] > 0` in $O(1)$; if blocked, project velocity along the tangent of `obs_grad_xy` (smooth wall-sliding instead of bouncing randomly or teleporting over walls!).

### Options Analysis

| Option | Description | Pros | Cons |
|---|---|---|---|
| **A. Rejection-Sampling Angle Loop (v01)** | Pick random angle, raycast up to 72 times until unblocked | Zero startup time; tiny RAM | Unpredictable runtime near corners/rocks; catastrophic warp divergence on GPU |
| **B. Full Reachability Table per `(s, y, x)`** | Pre-store every reachable cell list per origin | $O(1)$ random choice | Multi-GB RAM explosion; cannot adapt to variable speed/AI steering |
| **C. Precomputed Mobility Tensors + Obstacle SDF + Water Flow Fields + Wall-Sliding Kinematics** *(Recommended)* | ~35 MB precomputed per-species `speed_mult`, `energy_mult`, `obs_grad`, and `water_flow` fields | Strictly $O(1)$ per animal; zero rejection loops; natural navigation around mountains; 100% SIMD/GPU-friendly | Requires updating fields only if terrain topology changes dynamically (rare) |

### Best Solution
**Option C (Precomputed Mobility Tensors + Obstacle SDF & Water Flow Fields)**. Precompute the static terrain cost, obstacle SDF gradients, and geodesic water flow fields once per species at startup, and drive motion with continuous coordinates and wall-sliding sub-steps.

---

## 7. Mobility, Future Intelligence & Genetic Inheritance

### 1. Motion Model: Beyond Pure Brownian Motion

Pure Brownian motion (picking a fresh random angle `[0, 2π)` every turn) causes unrealistic jittering where net displacement grows only as $\sqrt{t}$. Instead, combine **Correlated Random Walk (CRW)** with **Utility Steering** behind a **pluggable Policy Interface**:

$$\text{Policy}:\quad \mathbf{o}_i \in \mathbb{R}^{D} \;\longmapsto\; (\Delta\theta_i,\; u_{\text{speed}, i},\; a_{\text{intent}, i})$$

where the observation vector $\mathbf{o}_i$ for animal $i$ contains compact, normalized local sensory features (`[energy_ratio, hydration_ratio, local_grass, grass_grad_xy, water_dir_xy, nearest_prey_rel_xy, nearest_pred_rel_xy, nearest_mate_rel_xy, herd_center_rel_xy, obs_grad_xy, local_density]`).

### 2. Three-Tier Intelligence Roadmap

Because the simulation engine only consumes `(Δθ, speed_throttle, intent)` from a policy function, you can upgrade intelligence **without rewriting the physics engine**:

| Tier | Policy Mechanism | How It Works | Strengths |
|---|---|---|---|
| **Tier 1 (v2 Baseline)** | **State-Weighted Utility Steering + CRW** | Analytical vector blend weighted by physiological urgency (starving → weight food; thirsty → follow `water_dir`; predator nearby → maximize flee vector; idle → smooth CRW persistence) | Fast, deterministic, interpretable, immediately lifelike |
| **Tier 2 (Evolutionary AI)** | **Heritable Tiny-MLP (Neuroevolution)** | Each individual's genome includes a compact neural net (`16 → 12 → 3`, ~240 `float32` weights ≈ `1 KB/animal`). Forward pass runs as one batched matrix multiply (`einsum` / GPU GEMM). Offspring inherit mutated weights! | Zero reward engineering needed; naturally evolves ambush tactics, water-hole camping, and dynamic fleeing via pure survival selection |
| **Tier 3 (MARL)** | **Shared Per-Species PPO / RL Policies** | Treat each species as a multi-agent RL policy trained via PyTorch/JAX rollouts with shaped survival/reproduction rewards (PettingZoo / RLlib / custom PPO loop) | Achieves high-sample-efficiency strategic policies faster than raw Darwinian evolution |

### 3. Parent-Offspring Inheritance Logic

**Yes—introduce bounded genetic inheritance with mandatory biophysical trade-offs.**

At birth, each heritable trait $g_k$ (and optional Tier-2 policy weight) is computed via **sexual crossover + Gaussian mutation**:

$$g_{\text{child}, k} = \text{clip}\!\Bigl(\alpha_k g_{\text{mother}, k} + (1 - \alpha_k) g_{\text{father}, k} + \mathcal{N}(0, \sigma_{\text{mut}, k}),\; g_{\min, k},\; g_{\max, k}\Bigr)$$

> [!WARNING]
> **Avoid the "Darwinian Demon" Trap**: If traits have benefits with no cost, evolution trivially drives `speed → max`, `vision → max`, `fight → max`, and `fertility → max` within 50 generations. Always bind every evolvable trait to a real physical cost:
> - **Higher `body_mass`** → stronger combat & energy reserve, **but** higher basal metabolism ($\propto M^{0.75}$) & lower agility.
> - **Higher `base_speed`** → better pursuit/escape, **but** quadratic movement energy burn ($\propto v^2$).
> - **Higher `vision_range`** → earlier detection, **but** higher constant per-turn neural basal energy cost.
> - **Larger `litter_size`** → faster reproduction, **but** smaller energy transfer per newborn (higher infant mortality).

### Options Analysis

| Option | Description | Pros | Cons |
|---|---|---|---|
| **A. Brownian / Circular Random Walk** | Stateless random direction + fixed species traits | Trivial to implement | Visually jittery; no goal-directed behavior or evolutionary adaptation |
| **B. Immediate Full MARL (PPO) from Day 1** | Deep RL agents from the start without heuristic baseline | Impressive learned behavior eventually | Extremely hard to debug whether collapse is a physics bug or an RL training bug; huge training cost |
| **C. Pluggable Policy Interface (Utility Steering → Neuroevolution / MARL) + Trade-off Genetics** *(Recommended)* | Ship v2 with CRW + Utility Steering & biophysical-tradeoff genome inheritance; swap in batched Neuroevolution or PyTorch/JAX MARL through the same tensor policy interface | Verifiable ecological baseline first; effortless drop-in upgrade to neuroevolution or PPO later; authentic emergent speciation | Requires defining the fixed observation tensor contract upfront |

### Best Solution
**Option C (Pluggable Policy Interface + CRW/Utility Baseline + Trade-off Inheritance)**. Lock down the normalized observation/action tensor contract in v2, launch with fast Utility Steering + Correlated Random Walk and trade-off-governed inheritance, and add Tier-2 batched Neuroevolution (or Tier-3 PyTorch PPO) as an interchangeable policy backend.

---

## 8. Visualization

### Answering the Dirty-Cell Refresh Question

> *Should you keep a map image and only update individual touched cells at every epoch?*

**Key Engineering Insight**: On a `500×500` map (`250k` pixels), refreshing the map pixels in vectorized NumPy takes **`< 0.5 ms`**. The real bottleneck in v01 (~150 ms/frame) was **Matplotlib** re-rendering axes, legends, fonts, and scatter collections every single frame—not refreshing map cells!
- For maps **$\le 1024 \times 1024$**: Vectorized full-buffer RGB composition is *faster* and simpler than Python-side dirty-cell bookkeeping.
- For maps **$> 2048 \times 2048$** (or real-time interactive viewports): Maintaining a persistent uint8 framebuffer and updating only `touched_indices` + dirty animal bounding boxes becomes genuinely beneficial.

### Options Analysis

| Option | Description | Pros | Cons |
|---|---|---|---|
| **A. Matplotlib Two-Panel Redraw (v01)** | Render map + line chart via `FigureCanvasAgg` every turn | Great chart typography; easy to customize | Slow (`5–15 FPS` encode speed); memory/CPU bottleneck for 1,000+ epoch runs |
| **B. Direct NumPy/Pillow/OpenCV Framebuffer + Streaming FFmpeg Pipe** *(Recommended for headless CLI)* | Compose map RGB directly in a `uint8` array, splat animals directly as anti-aliased dots/markers (colored by species or energy/trait!), draw a crisp lightweight bottom population chart & HUD, and pipe frames directly to FFmpeg | **20×–50× faster** (`200–600 FPS` encode); constant $O(1)$ RAM for 10,000-turn runs; zero Matplotlib overhead in hot loop | Slightly more manual layout code for the HUD/chart panel |
| **C. Real-Time GPU Viewport (ModernGL / VisPy / Taichi GUI / Pygame)** | Live interactive 60 FPS window with pan/zoom, click-to-inspect individual animal genome/vitals, toggle overlays (biomass, water flow, trails) | Incredible exploratory debugging & live presentation feel | Requires window/GPU context; awkward in headless CI/servers |
| **D. Decoupled Binary Replay + Offline Visualizers** | Simulation emits compact per-epoch replay chunks (NPZ/Zarr/Parquet); separate CLI renders MP4 video, Matplotlib trait-evolution plots, or spatial heatmaps | Re-render any angle/overlay (energy, trait drift, kill heatmaps) without re-running simulation | Extra disk I/O for long replays unless render stride is set |

### Best Solution
**Combine Option B + Option D**:
1. **Decouple simulation from rendering** with a configurable `render_stride` (e.g., render every turn for short runs, or every 5th/10th turn for 5,000-turn evolutionary runs).
2. Use a **Direct `uint8` Pixel Framebuffer Compositor** streaming into an **asynchronous FFmpeg pipe** for fast default `.mp4` generation (vectorized map update at $\le 1024^2$, dirty-index updates only if maps exceed $2048^2$), plus optional **end-of-run Matplotlib summary dashboards** (population trajectories, mean evolvable trait drift over generations, and spatial grazing/kill heatmaps).
3. Add an optional **interactive live viewer (Option C)** later consuming the exact same SoA state arrays.

---

## 9. Computation, Parallelization & GPU Architecture

### Why Multithreading Fails in Python—and What Actually Scales

- **Python `threading`**: Blocked by the GIL on CPU-bound logic; even in free-threaded Python, thousands of tiny `AnimalState` heap objects cause severe pointer-chasing cache misses and lock contention.
- **`multiprocessing`**: IPC serialization overhead across processes every turn completely dwarfs per-turn agent compute for tightly coupled spatial interactions.

### The Core Architectural Key: Structure-of-Arrays (SoA) + Race-Free Parallel Algorithms

Replace `list[AnimalState]` (**Array-of-Structures**) with contiguous **Structure-of-Arrays (SoA)** buffers pre-allocated to capacity $C$ (with dynamic doubling and periodic compaction of dead slots—zero GC pauses):

```python
# Contiguous SoA buffers (CPU NumPy/Numba OR GPU PyTorch/JAX/Taichi)
pos_x:      float32[C]      # Continuous X coordinate
pos_y:      float32[C]      # Continuous Y coordinate
heading:    float32[C]      # Radians in [0, 2*pi)
species_id: int16[C]        # Species index [0, S)
alive:      bool[C]         # Active slot mask
energy:     float32[C]      # Physical energy pool (EU)
hydration:  float32[C]      # Physical water reserve (HU)
age:        int32[C]        # Elapsed turns
experience: float32[C]      # Accumulated survival/hunt XP
genome:     float32[C, G]   # Heritable traits (+ optional MLP weights)
```

#### Solving the Three Parallelization Bottlenecks Deterministically

| Bottleneck | Naive Approach (Race Condition!) | Race-Free Parallel Pattern (CPU SIMD & GPU Safe) |
|---|---|---|
| **Spatial Neighbor Search** | Nested $O(N^2)$ loop or Python `dict[cell, list]` | **Spatial Hash Sort**: compute `cell_id = (y // B) * W_b + (x // B)`, sort indices by `cell_id` (radix sort / `argsort`), build `(cell_start, cell_end)` offset array → contiguous 3×3 cell scans |
| **Multi-Herbivore Grazing** | Parallel read-then-subtract → negative biomass | **Two-Pass Proportional Demand**: Pass 1 accumulates `total_demand[y, x]` via `scatter_add`; Pass 2 computes `ratio = min(1.0, biomass / total_demand)` and awards each animal `own_demand * ratio`. Zero negative values, 100% order-independent! |
| **Predation & Mating Conflicts** | Two predators kill the same prey simultaneously | **Two-Phase Propose → Resolve**: Phase 1 each predator/male proposes target ID + priority score; Phase 2 each target atomically accepts the single winning proposal and rejects all others |

### Compute Engine Options

| Option | Target Scale | Pros | Cons |
|---|---|---|---|
| **A. Python Multithreading / Multiprocessing** | Not recommended | Stdlib only | GIL / IPC bottlenecks; often *slower* than single-threaded NumPy |
| **B. NumPy SoA + Numba `@njit(parallel=True)`** | $10^2$ – $2 \times 10^5$ animals | Pure Python syntax compiled to multi-core native SIMD; runs on **every** CPU with zero CUDA requirement; sub-millisecond startup latency for small runs; effortless to test with `pytest` | Does not execute on GPU; requires separate PyTorch/JAX layer if training large neural RL models later |
| **C. Taichi (Single-Source CPU + GPU Kernels)** | $10^3$ – $5 \times 10^6$ animals | Write Python kernels once; switch `ti.init(arch=ti.cpu)` ↔ `ti.init(arch=ti.cuda/vulkan)` seamlessly; built-in GPU GUI framebuffer | Extra DSL dependency; less native ecosystem integration with PyTorch/JAX RL libraries |
| **D. PyTorch / JAX Tensor Engine** | $10^4$ – $10^7$ animals (or any scale with NN policies) | Native CUDA GPU acceleration (note: your existing `custom_tracing.py` already integrates PyTorch CUDA metrics!); zero CPU↔GPU copies when running **Neuroevolution** or **MARL (PPO)**; automatic batching across parallel environments (`jax.vmap`) | Higher kernel-launch overhead when $N < 5{,}000$; spatial hash / dynamic births are trickier to write purely in JAX/PyTorch than in Numba/Taichi |

### Visual Generation Optimization

1. **Direct Framebuffer Composition**: Eliminate Matplotlib from the per-turn loop; compose `uint8[H_out, W_out, 3]` directly in NumPy (or on GPU via a tiny shader/tensor scatter, copying only 1 compressed RGB frame per `render_stride` turns!).
2. **Asynchronous Background Encoder Thread**: Push finished RGB frames into a bounded `queue.Queue(maxsize=8)` consumed by a dedicated worker thread piping raw bytes to `ffmpeg`. Because `ffmpeg` runs as an external C subprocess, video compression runs **in true parallel** with the simulation loop (zero GIL interference!).
3. **Adaptive Render Stride**: Separate physics tick rate from video frame rate (`render_every_n_turns`) so 5,000-turn evolutionary runs produce crisp 30-second videos without encoding 5,000 frames.

### Best Solution
**Build on SoA Tensors + Spatial Hash Sort + Proportional Grazing + Propose-Resolve Matching**, with an engine choice based on your primary v2 roadmap:
- **Best All-Around CPU-First Engine**: **NumPy SoA + Numba `@njit(parallel=True)`** + **Direct Framebuffer & Async FFmpeg Pipe** — fastest development velocity, zero GPU hardware requirement, blazing speed up to ~200k animals, and cleanly testable under strict TDD.
- **Best AI/RL & GPU-Scale Engine** *(if Neuroevolution / MARL + CUDA GPU is a near-term priority)*: **PyTorch (with `torch.compile`) or JAX** sharing the exact same SoA tensor layout—zero CPU↔GPU bottlenecks for neural policies and seamless scaling to millions of agents.

---

## Cohesive Blueprint Summary (All 9 Layers Combined)

| # | Layer | Recommended Best Solution |
|---|---|---|
| 1 | **Animal Characteristics** | 3-tier `SpeciesProfile` + heritable `Genome` + mutable `DynamicState`; decouple `vision_range` vs. `attack_range`; add `hydration`, `basal_metabolism`, `breeding_cooldown` |
| 2 | **Number System** | Hybrid: open-ended physical pools (`EU`, `HU`, turns, cells) with Log-Normal/Poisson/Beta sampling + `[0, 1]` ratios & sigmoid probabilities for decisions |
| 3 | **Intra-Species** | Stateless local spatial neighbor forces (herding/packs/territoriality via `gregariousness`) + fitness-weighted pair-encounter mating with conserved parental energy |
| 4 | **Inter-Species** | Typed interaction matrix (`PREDATION` / `COMPETITION`); two-stage chase + contact logistic contest powered by maturity, vitality, experience, terrain, and allies + Hawk-Dove retreat |
| 5 | **Map Attributes** | Multi-channel `float32[H, W]` rasters (grass, forest/cover, shallow/deep water, rock) initialized from PNG/YAML with logistic biomass regrowth & shore-dilated `drinkable_mask` |
| 6 | **Map-Mobility** | Precompute compact (~35 MB) per-species `speed_mult`, `energy_mult`, `obstacle_SDF_gradient`, and geodesic `water_flow_field` + continuous wall-sliding motion |
| 7 | **Mobility & AI** | Correlated Random Walk + Utility Steering behind a fixed Tensor Policy Interface (upgradeable to Neuroevolution / PPO) + crossover/mutation inheritance with biophysical trade-offs |
| 8 | **Visualization** | Decoupled simulation & rendering: direct `uint8` pixel framebuffer + lightweight HUD piped to FFmpeg (vectorized refresh $\le 1024^2$) + optional binary replay & post-run analytics |
| 9 | **Computation** | SoA contiguous buffers + spatial-hash cell sorting + proportional grazing + propose-resolve matching on **NumPy+Numba** (CPU-first) or **PyTorch/JAX** (GPU+RL-first) + async FFmpeg thread |
