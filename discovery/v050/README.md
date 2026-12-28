# P308 blind warm histories

One whole trajectory per row, seed 308. The inputs are plateau energy
relative to the P306 energy density at 200 GeV and the dimensionless
rate k. Draw 256 independent pairs uniformly on [0.64,1.2] × [0.001,0.004].
Reserve **all** k > 0.0035 (49 histories) and 25 random interior parents.
Train on 141 and select on 41. Each job sees only the two scaled inputs
and one standardized log output. The sweep uses the leading rotating
solution through 1 MeV, with a check on the residual forcing.
The high-resolution reference in P308 additionally transports the first
mixing correction.

The [frozen cards](frozen.json) give the expressions, constants, training
hashes and validation Pareto sets. Divide inputs by `divisor`, then
predict log output as `center + spread * real.winner.expr`. Peak
temperature is in units of 200 GeV. The search uses the v0.4.0 protocol
with PySR, 24 and 168 iterations, seeds 113, 227 and 349, a paired
target shuffle and the smallest expression within 2% of best validation
RMSE. The [sealed test scores](holdout.json) use absolute natural log
error. Here are the medians across all 74 test histories.

| Target | Constant | Log-linear | Shuffled | PySR | Worst PySR |
|---|---:|---:|---:|---:|---:|
| Peak | .06894 | .003322 | .06842 | .001371 | .004223 |
| C₁ | .002078 | .000623 | .002078 | .00002365 | .00009306 |
| Ωosc h² | .5911 | 1.6281 | .8768 | .5302 | 3.6180 |

All predictions are finite. Peak and C₁ are useful interpolants over
the tested distribution. A factor of 37 error on the oscillator
challenge rules out substituting the fit for propagation. The start
rule clips the initial z and changes the dilution history.

## Reproduce separately on a compute host

From the repository root with the project environment activated, use
a fresh scratch directory. Each Julia worker runs serially. Limit
concurrency to suit available RAM.

```bash
root=$PWD
cd "$(mktemp -d)"
python "$root/discovery/v050/parents.py"
python "$root/discovery/v040/partition.py" p308 70
touch fit/closed
for n in 24 168; do
  for i in {0..8}; do
    python "$root/discovery/v040/search.py" fit "$i" 9 "$n" > "search-$i-$n.log" 2>&1 &
  done
  wait
done
digest=$(python "$root/discovery/v050/freeze.py")
python "$root/discovery/v040/score.py" frozen.json "$digest" > holdout.json
```

To rescore without training, run the parent generator, then use the
committed frozen file and its SHA-256
`efcc9a80e58c6dafdd2af70924902744c08944aeab6b5e761986bf0a1213a887`
as arguments to the scoring command. No Julia process runs during
ordinary proposal verification.
