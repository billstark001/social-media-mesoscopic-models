# Kinetic numerical regression

Run the normal suites with `go test ./...` and
`python -m unittest discover -s tests -p 'test_*.py'`.

`kinetic_regression.py` compares independently built source trees using the same
external requests and public-API probe. Historical fixtures, probe sources,
executables and results belong outside this repository; they are not production
compatibility layers or checked-in golden output.

```powershell
python tests/kinetic_regression.py --baseline-root <frozen-source> --candidate-root <candidate-source> --cases <requests.jsonl> --probe-source <probe.go> --output <external-results>
```

Use `--help` for backend and baseline reuse options. The probe receives the same
case input as both CLI executables and must use APIs available in both source
trees. Request preparation must not depend on either implementation.

The gate compares decoded float64 bits, array shapes, field presence, nulls,
stopping decisions, trace continuation and progress events. Only elapsed-time
fields are excluded. Positive and negative zero remain distinct. Source,
toolchain, request, probe and binary fingerprints are retained in the external
manifest. Compare each backend against the same baseline backend; cross-backend
tolerance checks are a separate numerical experiment.
