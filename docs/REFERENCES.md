# Parameter references

Simulation numbers are **stylized** for algorithm comparison. The citations below justify **order-of-magnitude** choices (barometric floor separation, indoor GNSS weakness, typical smartphone sensor noise), not a calibrated clone of any one deployment.

## Barometric / floor-height pressure

- **Lapse rate:** We use ~**0.12 hPa per meter** of altitude (standard atmosphere near sea level), so **~0.36 hPa per 3 m floor** → means `1013.25 - 0.36 × (j - 1)` hPa on floor `j`. This matches the rule-of-thumb that barometers can resolve floor-level changes when vertical separation is a few meters and noise is modest.
- **Vanini, S. and Giordano, S.** “Adaptive context-agnostic floor transition detection on smart mobile devices.” *IEEE PerCom Workshops*, 2013, doi:10.1109/PERCOMW.2013.6529447. Detects floor changes from the barometric pressure sensor on off-the-shelf smartphones, supporting the premise that phone barometers can resolve level changes of a few meters.
- **Xia, H. et al.** “Using multiple barometers to detect the floor location of smart phones with built-in barometric sensors for indoor positioning.” *Sensors*, 15(4):7857–7877, 2015, doi:10.3390/s150407857. Uses reference barometers on each floor because absolute pressure drifts with weather and location. This motivates our **low / medium / high** σ tiers as controlled stress tests, and our stated limitation that the simulator has no pressure drift.

## Indoor GPS / signal strength proxy

- **Liu, H. et al.** “Survey of wireless indoor positioning techniques and systems.” *IEEE Transactions on Systems, Man, and Cybernetics*, 2007. GNSS is often **unavailable or degraded indoors**; our normalized GPS channel (weak mean indoors, stronger on “roof” level) is a abstract stand-in for that asymmetry, not a measured C/N₀ model.
- **Dropout rate and duration:** Literature and practice report **sustained** GNSS outages in parking structures (multipath, structure attenuation). We sweep **start probability** `p_drop` and **burst length** `D` timesteps to separate “frequent short gaps” from “rare long gaps” under the same decoder assumptions.

## How we use this in the project

| Simulation choice | Rationale (high level) |
|-------------------|-------------------------|
| 3 m per floor, ~0.36 hPa step | Consistent with barometric floor-hopping at few-meter scale |
| σ_P 0.05–0.50 hPa | Spans “ideal lab” to “harsh / drift-heavy” relative to ~0.36 hPa floor spacing |
| GPS dropout bursts | Models contiguous outages, not only independent single-step drops |
| Floors 3 / 5 / 8, trips 20–100 steps | Scales state space and sequence length for complexity and error accumulation |

**Report wording:** State conclusions about **Viterbi vs naive snap under these simulated assumptions**; cite the above when explaining why barometric and indoor-GPS abstractions are reasonable, not when claiming validated garage accuracy.
