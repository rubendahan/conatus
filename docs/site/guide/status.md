# Status of features

Each public feature of Conatus has one of three levels. The level says how far a result can be
trusted without checking it yourself, from the tests that exist and the bugs found so far. The
same level appears at the top of each guide page and in `llms.txt`.

- **Stable**: the tests compare the feature with an analytic value, a published value or an
  independent method, and no wrong result without a warning was found in it this month.
- **Beta**: the feature works and is tested, but a wrong result without a warning was found in it
  this month, or its tests mostly compare the code with itself, only run it, or were checked by
  reading. Check its results with the residuals, the resolution checks and a second resolution.
- **Experimental**: the feature may change in a minor release without a deprecation, and its tests
  are few. The features of {doc}`experimental` also emit an `ExperimentalWarning` on first use.

The levels follow two rules. A feature in which a wrong result without a warning was found this
month is not stable, even after the fix. A feature whose evidence is only self-consistency (the
code compared with itself), execution or reading is not stable. The evidence column uses these
letters: A, analytic value; R, published value reproduced; I, independent implementation; C,
convergence or an invariant only; S, self-consistency; X, executed only; H, read by a person.
The wrong results found, and what was fixed, are listed in the changelog.

<!-- feature-status-table -->

The validation checks that anyone can rerun on their own machine are on {doc}`validation`.
