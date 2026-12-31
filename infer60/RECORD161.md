# H161 · Forecast record

[Decision, algorithm and proof](PROTOCOL161.md) · [All control file digests](probes154/sealed.json) · [New prediction digests](probes161/sealed.json) · [Timings](probes161/times.csv) · [Scoring](score162.py)

The procedure at commit [891733de](https://github.com/Quan05-TP/CoRe-NO/commit/891733de54c6162907b5a0bf01d6efc695a7b57c) was fixed before forecasting. Eight workers each completed one panel at both gaps. There are 256 new prediction files, 16 common candidate banks and 256 previous control files. Each forecast has 341 previously frozen outputs and 83 additional outputs. Prior outputs are read with the H154 lock. Training slots are repeated fits, not independent samples of the physical process.

| Record | SHA-256 |
|---|---|
| Instrument inventory | `0c768f57fcad2a622491effcd33444ba4ce99f93bf2ea25e65f536d6cb26f8b8` |
| H154 controls | `36b87fb90538fc97ad1fdbf820d939c4e812550e605e7bc426daefb45441ea62` |
| H161 laws and additional outputs | `undefined` |
| H161 archive | `undefined` |

The solver cost column repeats for each slot and clock in a panel at one gap. It was incurred once per common set of recordings. The matched update timer is for a vectorized call with twenty alternative references plus one check, not twenty independent invocations. It excludes reference estimation.

The next command is `python -Bu -m infer60.score162 score162a . J undefined`, with a distinct visible GPU and integer J in 0 through 7. After all eight finish use J equal to `summary` on CPU. Code runs from the shared cluster working directory with the frozen model, reader, observation-cache and prediction files present. No evaluation label is required for the prediction command.
