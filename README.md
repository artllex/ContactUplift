# Contact Uplift

Which contacts have enough incremental value to justify their cost? This adaptation retains the X-Learner core, cross-fitted propensity and outcome estimates, inverse-probability weights and adjustment to the IPW average effect. Tree counts are reduced for the demo. Propensity AUC is measured on held-out folds.

The original analysis used successful contact as treatment. This simulation instead assigns a call attempt with probability depending on an observed feature. Its known effect varies across two groups. An attempt is recommended when predicted uplift times a fictional margin exceeds a fictional cost.

In the seeded run the simulated average effect is 0.061 and IPW estimates 0.066. The policy produces 5.50 synthetic units per person versus 1.11 for calling everyone. This comparison uses the known simulation effects on the same population. The global adjustment uses all outcomes. Independent policy evaluation and evidence about assignment would be required for real campaigns.

## Reproduce the example

Use Python 3.11 in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python model.py
python -m pytest -q
```

This standalone reconstruction uses generated data only. All reported metrics describe the simulation. The historical dataset, database connections, fitted model files and operational configuration are excluded.
