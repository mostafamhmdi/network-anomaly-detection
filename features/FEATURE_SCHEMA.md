# Feature Schema — v1.0.0 (starter)

> Complete this document while implementing `data/feature_engineering.py`.

## Features

| Feature | Type | Description | Transformation |
|---|---|---|---|
| `hour` | int | Hour of day (UTC) | `event_timestamp.dt.hour` |
| `day_of_week` | int | 0=Monday … 6=Sunday | `event_timestamp.dt.dayofweek` |
| `bytes_mean_1H` | float | Mean bytes per `src_ip` in the last hour | rolling window |
| ... | ... | ... | ... |

## Schema version

`1.0.0`

## Missing-value handling

Document the policy used for each feature (e.g., median imputation, `UNKNOWN`, forward-fill).

## Categorical encoding

Document the encoder, the handling of unseen values, and the output column names.
