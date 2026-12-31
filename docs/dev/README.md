# Developer notes

Working material, not user documentation: tuning variables, niche procedures and
status-tracked plans. The user guides are one level up, in `docs/`.

- [ENV-VARS.md](ENV-VARS.md): tuning and debug environment variables, the long tail. Behavior-visible variables stay documented where the feature is ([USAGE.md](../USAGE.md), [MODELS.md](../MODELS.md), [HIP.md](../HIP.md#switches)).
- [card-comparison.md](card-comparison.md): comparing two cards for long prompts and long replies.
- [gemma4-resident-plan.md](gemma4-resident-plan.md): measurements and plan behind `STRATA_G4_RESIDENT`. The shipped behavior is in [MODELS.md](../MODELS.md#run-the-whole-model-on-the-card-experimental).