# Configuration profiles

- `inria.json`: primary Section 4.3 settings, 1000-pixel crop and batch 24.
- `massachusetts.json`: primary schedule with 300-pixel crops and explicit translation choice.
- `inria_alternate_schedule.json`: the different learning-rate/batch setting printed later in Section 4.3.
- Root `gpu_config.json`: full configured widths, batch 2 and 256-pixel crops as a starting profile.

Config paths resolve relative to the file that contains them. No profile is a claim of tested memory use or reproduced paper results. See [implementation notes](../docs/IMPLEMENTATION.md).
