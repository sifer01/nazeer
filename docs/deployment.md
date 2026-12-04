# Deployment

## Containers

```bash
docker compose --profile app up -d --build --wait                  # app and database
docker compose --profile app exec app nazeer ingest corpus/cases.jsonl
python scripts/smoke.py http://127.0.0.1:8000                      # release checks
```

The image runs as a non-root user with a read-only file system, and has the search models built in, so it downloads nothing when it runs.

## Metrics and tracing

`/metrics` serves Prometheus metrics: requests and time by route, time in each search and answer stage, answers by outcome, and claims dropped by the quote check. `/health` says the process is up; `/ready` says the database is too.

Tracing is on when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. Outside the image, install the `telemetry` extra.

```bash
NAZEER_OTLP_ENDPOINT=http://jaeger:4318 docker compose --profile app --profile observe up -d --wait
```

Prometheus is then on http://127.0.0.1:9090 and Jaeger on http://127.0.0.1:16686.

## Kubernetes

The Helm chart in `deploy/helm/nazeer` runs two replicas with health probes, non-root containers, PostgreSQL with a network policy, and a job that loads the demo cases. Terraform in `deploy/terraform` installs it with a generated database password. To try it on a local [kind](https://kind.sigs.k8s.io) cluster:

```bash
kind create cluster --name nazeer
docker compose --profile app build app
docker save --platform linux/amd64 nazeer:local -o nazeer.tar && kind load image-archive nazeer.tar --name nazeer
terraform -chdir=deploy/terraform init
terraform -chdir=deploy/terraform apply
kubectl --context kind-nazeer -n nazeer port-forward service/nazeer 8000:8000
```

Terraform's state file holds the password and is ignored by Git.

## Before exposing it to a network

There is no sign-in and no rate limit, and `/metrics` and `/docs` are open. The Compose setup listens only on your own computer. Put an authenticating proxy in front before anything else can reach it.

## Continuous integration

`.github/workflows/ci.yml` runs four jobs: lint and tests with a real database and browser; an image build followed by the release checks; Helm and Terraform validation; and a secret scan of the history.
