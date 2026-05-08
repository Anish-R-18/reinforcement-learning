# Smart Grid-Aware Multi-Room HVAC Optimization using Deep Reinforcement Learning

A production-quality Deep RL project that trains DQN and PPO agents to optimally
control a multi-room HVAC system while minimizing electricity cost, maximizing
occupant comfort, and responding to real-time grid signals (time-of-use pricing,
demand-response events, rooftop solar generation).

---

## Project Structure

```
hvac_rl/
├── config/config.yaml          # Central YAML configuration
├── env/hvac_env.py             # Gymnasium environment (HVACEnv)
├── agents/
│   ├── dqn_agent.py            # DQN agent (SB3 wrapper + action flattener)
│   └── ppo_agent.py            # PPO agent (SB3 wrapper)
├── baselines/rule_based.py     # Thermostat, Schedule, PriceResponsive controllers
├── simulations/
│   ├── occupancy.py            # Markov-chain room occupancy
│   ├── weather.py              # Diurnal outdoor temperature & irradiance
│   ├── pricing.py              # TOU tariff + demand-response events
│   └── solar.py                # Rooftop PV generation (NOCT model)
├── utils/
│   ├── helpers.py              # load_config(), set_global_seed(), etc.
│   ├── logger.py               # Rotating-file structured logger
│   └── metrics.py              # Energy cost, comfort, peak demand metrics
├── visualization/plots.py      # Matplotlib/Seaborn plotting utilities
├── analysis/advanced.py        # Statistical tests, sensitivity analysis
├── train_dqn.py                # DQN training entry point
├── train_ppo.py                # PPO training entry point
└── evaluate.py                 # Evaluation & comparison pipeline
```

---

## Environment Details

| Property | Value |
|---|---|
| **Observation space** | `Box(float32)`, length `2·N + 6` (room temps, occupancy, outdoor temp, solar kW, price, DR flag, time sin/cos) |
| **Action space** | `MultiDiscrete([3]×N)` — per room: 0=off, 1=cool, 2=heat |
| **Reward** | `−energy_cost − comfort_penalty − dr_penalty` |
| **Episode length** | 288 steps (24 h at 5-min intervals) |
| **Num rooms** | 4 (configurable) |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify environment instantiation

```python
from env.hvac_env import HVACEnv

env = HVACEnv()
obs, info = env.reset()
print("Obs shape:", obs.shape)   # (14,) for 4 rooms

obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print("Reward:", reward)
```

### 3. Train DQN

```bash
python train_dqn.py --timesteps 500000 --log-dir logs/dqn --save-path models/dqn_hvac
```

### 4. Train PPO

```bash
python train_ppo.py --timesteps 500000 --log-dir logs/ppo --save-path models/ppo_hvac
```

### 5. Evaluate & compare

```bash
python evaluate.py \
    --dqn-model models/dqn_hvac \
    --ppo-model models/ppo_hvac \
    --n-episodes 20 \
    --output-dir results
```

### 6. Monitor training (TensorBoard)

```bash
tensorboard --logdir logs/
```

---

## Configuration

All parameters live in `config/config.yaml`.  Key sections:

| Section | Key parameters |
|---|---|
| `environment` | `num_rooms`, `episode_length`, `timestep_minutes`, `target_temp` |
| `hvac` | `max_power_per_room`, `cop_cooling`, `cop_heating` |
| `grid` | `base_price`, `peak_price`, `peak_hours`, `demand_response_probability` |
| `solar` | `panel_capacity_kw`, `efficiency`, `location_lat` |
| `training` | `total_timesteps`, `learning_rate`, `batch_size`, `gamma`, `seed` |
| `evaluation` | `n_eval_episodes`, `deterministic` |

---

## Simulators

| Simulator | Model |
|---|---|
| **Occupancy** | Markov chain with hour-of-day transition probabilities |
| **Weather** | Cosine diurnal curve + Gaussian noise + seasonal offset |
| **Solar** | Half-sine irradiance bell × NOCT temperature derating × inverter efficiency |
| **Pricing** | TOU two-tier tariff with stochastic DR events (Bernoulli trigger, ~30-min duration) |

---

## Agents

| Agent | Notes |
|---|---|
| **DQN** | Requires `FlattenMultiDiscreteWrapper` to convert `MultiDiscrete→Discrete` |
| **PPO** | Supports `MultiDiscrete` natively — no wrapper needed |

---

## Baselines

| Baseline | Strategy |
|---|---|
| `ThermostatController` | Bang-bang with configurable deadband |
| `ScheduleController` | Setback during unoccupied hours |
| `PriceResponsiveController` | Pre-cool before peak, curtail during DR events |

---

## Requirements

```
gymnasium==0.29.1
stable-baselines3==2.3.2
numpy==1.26.4
pandas==2.2.2
matplotlib==3.9.0
seaborn==0.13.2
pyyaml==6.0.1
torch==2.3.0
scipy==1.13.0
tqdm==4.66.4
```
