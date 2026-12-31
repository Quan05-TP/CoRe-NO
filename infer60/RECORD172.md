# H172 · Frozen PDE-OBS predictions

[Public decision](https://github.com/Quan05-TP/CoRe-NO/blob/769c1be8d8bfff4cd05f31a881794ab9a472ae23/infer60/PROTOCOL172.md) · [Prior control arrays](probes171/sealed.json) · [Prediction arrays](probes172/sealed.json) · [Shared costs](probes172/times.csv) · [Scoring](score173.py)

Each of the eight A800 workers finished its own family and gap. There are 128 prior and 128 additional predictions plus eight shared sets of fitted laws. Each prediction file holds 200 records by two requests. The 398 experimental columns include the 341 old outputs. Do not interpret the alternative deployments and ablations as independent baseline architectures. The primary is H168_Restore168. No loss on these records has been used. The saved predictions and targets stay on the cluster.

| Record | SHA-256 |
|---|---|
| Observations | `67d4056dbddf7a99e1a350df8d0d28775ed449d7990c5b25908b0d4f9d4493ae` |
| Prior outputs | `2ba43d6a03477ad5ee8393b58ac231b443d3248a3a29f9c2f51555349124a823` |
| Additional outputs | `b4107425e559a5fc3bbd69d6dc68305f99b9ad4097fc239e4dfe0cc98b5bae96` |
| Shared summary archive | `5db19cc19eaa05da3a957ae431ea0faf2944b6a768a919011e9e8edf1cda3e4a` |

Run the command below from the shared project root on a separate allocated device for each worker number from 0 through 7. After all report completion, run it once more with the worker argument set to `summary`.

```sh
python -Bu -m infer60.score173 score173a . "$WORKER" b4107425e559a5fc3bbd69d6dc68305f99b9ad4097fc239e4dfe0cc98b5bae96
```

The sealed identifiers refer to files on the original installation. Timing metadata and hardware-dependent numerical digests require fresh seals on reruns.
