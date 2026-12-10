# EspressoRL

## Summary

EspressoRL is a machine-agnostic espresso dial-in service. The Gaggimate
adapter receives completed shots over MQTT, stores physical shot history, and
returns one bounded recipe recommendation at a time.

The optimizer is Consecutive Preferential Bayesian Optimization (CPBO). Its
only subjective observation is an oriented comparison:

- new shot is better
- anchor shot is better
- no noticeable difference

Numeric ratings, derived taste rewards, and fabricated physics observations
are not part of the optimizer or community-data contracts.

## Purpose

EspressoRL keeps recipe experiments isolated by bean, grinder, profile,
basket, machine, user, and taste-goal context. It distinguishes recipe settings from
physical shots, retains repeated shots at the same recipe, and never records a
machine failure as a taste tie.

The code follows ports and adapters:

- `domain`: canonical espresso, CPBO, and NEUBAY policy models
- `application`: shot, recommendation, preference, live-assist, and local-data use cases
- `ports`: interfaces required by the core
- `adapters`: MQTT, SQLite, local dashboard, Visualizer/Sprofiler/Gaggiuino export, and model-loader adapters
- `optimizers`: machine-independent CPBO inference, acquisition, and offline model trainers

## Installing

Create `data/options.json` from the example and set the MQTT connection:

```bash
mkdir -p data
cp data/options.example.json data/options.json
```

Minimum container configuration (state is stored locally in `/data/espresso_rl/espresso_rl.db` via SQLite):

```json
{
  "mqtt_host": "192.168.1.85",
  "machine_id": "gaggimate:YOUR_TOPIC_ID",
  "optimizer_mode": "cpbo"
}
```

Start the service:

```bash
docker compose up -d --build --remove-orphans
docker compose logs -f espresso-rl
```

The Compose stack does not include an MQTT broker. Gaggimate and EspressoRL
must use the same reachable broker.

## Usage

Gaggimate publishes:

```text
gaggimate/{topic_id}/shot/profile
gaggimate/{topic_id}/machine/state
gaggimate/{topic_id}/rl/preference
gaggimate/{topic_id}/rl/shot/correction
gaggimate/{topic_id}/rl/recommendation/decision
gaggimate/{topic_id}/rl/recommendation/apply
gaggimate/{topic_id}/rl/shot/live
```

EspressoRL publishes retained state on:

```text
gaggimate/{topic_id}/rl/recommendation
gaggimate/{topic_id}/rl/status
```

The retained recommendation topic is the recommendation lifecycle authority.
An accepted recommendation remains there for next-shot attribution without
remaining actionable; ignored recommendations and recommendations consumed by
a completed shot are cleared with an empty retained payload. The status topic
is diagnostic and must not create or clear recommendation state.

It also publishes non-retained QoS 1 delivery receipts on:

```text
gaggimate/{topic_id}/rl/shot/ack
```

Gaggimate retains the immutable shot locally until EspressoRL responds with
`accepted` or `already_processed`. Missing or explicitly transient receipts
retry with backoff; permanent validation failures do not retry.
The shot carries a positive `record_revision` and a `reprocess` flag. Receipt
schema 3 echoes that revision, allowing firmware to ignore an acknowledgement
for a locally corrected older revision without maintaining per-attempt IDs or
payload hashes.
Update firmware and container together: the obsolete firmware schema-2 receipt
and attempt/hash delivery envelope are no longer used. Integrity hashes remain
part of the firmware's local artifact storage.

During an eligible shot, Gaggimate also publishes non-retained QoS 0 live
telemetry at 4 Hz. EspressoRL validates and persists the live session for
real-time consumers, including explicit sequence gaps. The completed QoS 1
shot remains the authoritative training record and reconciles the temporary
live samples.

The first valid shot establishes a baseline. CPBO then proposes exactly one
quantized recipe and identifies its comparison anchor. After the candidate is
pulled, the user compares it against the displayed reference and taste goal, or
chooses "Can't compare / don't remember" to continue without supplying a label.
CPBO emits the next candidate. `best_incumbent` and `global_previous` comparison modes are
configured under `cpbo.comparison_mode`.

Taste goals are selected on Gaggimate as balanced or categorical custom
targets. Changing the goal creates or resumes a separate run for the same
bean/grinder/profile context. CPBO still consumes only pairwise preferences;
the goal is retained as context for comparison integrity and future offline
conditional models.

Apply acknowledgement records only what the adapter accepted. Actual next-shot
data determine whether grind, dose, and output were followed.

## Documentation

- [CPBO mathematics and persistence](docs/cpbo.md)
- [Operations](docs/operations.md)

## Development

```bash
uv sync
uv run python -m unittest discover -s tests -v
uv run python -m compileall -q src tests
```

On this Windows installation, `uv` is available at
`C:\Users\David\.local\bin\uv.exe`.

## License

EspressoRL is licensed under the GNU Affero General Public License v3.0 or
later. See [LICENSE](LICENSE).
