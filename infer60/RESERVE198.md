# Independent simulations with fresh draws

Keep the eight H193 interventions as separately reported development-family tests. Use exactly 256 new recordings per intervention at seed 27860271. Each receives two requests with the H193 randomized ages. The simulation definitions and time-step checks stay fixed. The 2,048 new draws do not make the eight cases new physical systems. Do not inspect their target values, tune or choose among methods by their performance. Freeze all proposals and prediction hashes before scoring. Publish all results, including numerical failures. If one recording fails, keep its denominator and score a zero prediction. For Hidden apply each answer twice, once against each possible truth. Use paired resampling by recording, keeping all requests and hidden alternatives together. Report both centered and uncentered metrics and the .025 unnormalized lower bound. Keep this family entirely separate from the independent-source and spectrum-shift public checks.

Simulation command on each device with independent slot IDs 0 through 7

```sh
python -Bu -m infer60.simulate193 sim198a . "$i" 256 27860271
```

After all slots finish, invoke the same module with `sim198a . summary`. Report the inventory digest. No target arrays leave the cluster.
