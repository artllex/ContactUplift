# Contact Uplift

**[Read the original notebook](uplift.qmd)**

This Quarto notebook explores customer contact groups, alternative control definitions, propensity models, cross-fitted X-Learners and the economics of a contact policy. Successful contact is the original treatment. Group labels include both NO_REACH and NOT_REACHED. Check their mapping before interpreting the comparisons. The analysis alone does not establish a causal effect.

## Source and reproducibility

The file above is an unchanged historical source snapshot, including exploratory branches and comments. It requires the original data environment and supporting modules that are not bundled here. It contains database access calls. Review the source before running it. No customer dataset, credentials or trained model files are included.

## Separate synthetic example

The [runnable example](examples/README.md) is a later, simplified reconstruction. Run its commands from the `examples` directory. Its tests and metrics apply only to generated data. They do not validate the historical model.
