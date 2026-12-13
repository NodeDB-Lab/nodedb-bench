# nodedb-bench

FluxBench suites comparing NodeDB Origin, NodeDB Lite, SQLite, and Redis for NodeDB contributors and performance engineers.

## Suites

Fifteen benchmarks cover micro-operations, application workloads, and graph queries.

### Micro

| Target | Path | Scope | Requirements |
| --- | --- | --- | --- |
| `micro_kv` | `benches/micro/kv.rs` | Origin KV, Lite KV, Origin Document, SQLite, NodeDB RESP, Redis | `origin`, `lite`, `NODEDB_BIN`, Redis on `:6379` |
| `micro_document` | `benches/micro/document.rs` | Origin Document, Lite Document, SQLite JSON1 | `origin`, `lite` |
| `micro_batch` | `benches/micro/batch.rs` | 1,000-row batch insert on Origin, Lite, SQLite | `origin`, `lite` |
| `micro_field_index` | `benches/micro/field_index.rs` | `FieldIndex` and sidecar lookup vs sequential scan | — |
| `micro_lite_vector` | `benches/micro/lite_vector.rs` | Lite HNSW build (1k × 384d) and search (1k × 32d) | `lite` |
| `micro_distance` | `benches/micro/distance.rs` | Typed SIMD distance kernels (`F32`, `F16`, `BF16`) | — |
| `micro_lite_graph` | `benches/micro/lite_graph.rs` | Lite 10k-edge insert and 2-hop BFS | `lite` |
| `micro_shape_eval` | `benches/micro/shape_eval.rs` | Sync `ShapeDefinition::could_match` over 1,000 shapes | — |

### Workload

| Target | Path | Scope | Requirements |
| --- | --- | --- | --- |
| `workload_ycsb` | `benches/workload/ycsb.rs` | YCSB A–F over 100k Zipfian records | `origin`, `lite` |
| `workload_catalog` | `benches/workload/catalog.rs` | 50k-product point reads, category browse, mixed CRUD | `origin` |
| `workload_ingest` | `benches/workload/ingest.rs` | Sequential, batched, and mixed tail-read ingest | `origin` |
| `workload_lite_cold_start` | `benches/workload/lite_cold_start.rs` | Reopen `NodeDbLite` with 1k vectors and 10k edges | `lite` |
| `workload_array_genomics` | `benches/workload/array_genomics.rs` | VCF-shape sparse array slice and coord lookup vs document | `lite` |

### Graph

| Target | Path | Scope | Requirements |
| --- | --- | --- | --- |
| `graph_graphalytics` | `benches/graph/graphalytics.rs` | PageRank, WCC, CDLP, LCC, SSSP on R-MAT scale 14 | `NODEDB_BIN` (pgwire `:6390`) |
| `graph_lsqb` | `benches/graph/lsqb.rs` | Labelled subgraph `MATCH` queries q1–q9 on SNB graph | `NODEDB_BIN` (pgwire `:6391`) |

## Prerequisites

- **Rust 1.96+**: matches `rust-version = "1.96"` in `Cargo.toml`.
- **`NODEDB_BIN`** (optional): path to the `nodedb` binary for `micro_kv`, `graph_graphalytics`, and `graph_lsqb`.
- **Redis** (optional): listening on `127.0.0.1:6379` for `micro_kv` wire comparisons.
- **Postgres**: not required. Graph suites spawn NodeDB pgwire listeners directly.

### Local workspace development

Copy `.cargo/config.toml.example` to `.cargo/config.toml` to resolve NodeDB crates from sibling checkouts.

```sh
cp .cargo/config.toml.example .cargo/config.toml
```

Adjust relative paths in `.cargo/config.toml` if `nodedb` or `nodedb-lite` sits elsewhere. Cargo ignores `.cargo/config.toml` in git status.

## Running benchmarks

Run all default-feature benchmarks:

```sh
cargo bench
```

Run a single benchmark target:

```sh
cargo bench --bench micro_distance
```

Run an in-process Origin engine target (`origin` feature):

```sh
cargo bench --bench workload_catalog --features origin
```

Run a target that requires both `origin` and `lite` features:

```sh
cargo bench --bench micro_kv --features origin,lite
```

Run all benchmarks including `origin` and `lite` targets:

```sh
cargo bench --all-features
```

Filter benchmark functions by regex:

```sh
cargo bench --bench micro_field_index -- build_50
```

Write structured reports:

```sh
cargo bench --bench micro_distance -- --format json --output target/fluxbench/distance.json
cargo bench --bench micro_distance -- --format html --output target/fluxbench/distance.html
```

Compare against a saved baseline:

```sh
cargo bench --bench micro_distance -- --baseline target/fluxbench/baseline.json
```

### CLI flags

| Flag | Purpose |
| --- | --- |
| `--bench <name>` | Select one `[[bench]]` target |
| `--features origin` | Enable in-process `nodedb` Origin engine targets |
| `--features lite` | Enable `nodedb-lite` targets |
| `--format <fmt>` | Set output format (`human`, `json`, `csv`, `html`, `github-summary`) |
| `--output <path>` | Write formatted report to file |
| `--baseline <path>` | Compare current run against saved JSON baseline |
| `--save-baseline` | Persist baseline JSON after run |

## Disk baseline

`scripts/disk-io.fio` measures the io_uring paths of one disk: a 4k write with `fdatasync`, random reads and sequential transfers. It needs `fio` and Linux.

```sh
fio --directory=<dir on the disk> scripts/disk-io.fio
rm <dir on the disk>/nodedb-fio.tmp
```

## Configuration (`flux.toml`)

`flux.toml` sets FluxBench defaults. Macro attributes on `#[flux::bench]` and CLI flags override `flux.toml`.

| Section | Key | Value | Purpose |
| --- | --- | --- | --- |
| `[runner]` | `samples` | `10` | Fixed samples per benchmark |
| `[runner]` | `timeout` | `"120s"` | Worker timeout per benchmark |
| `[runner]` | `bootstrap_iterations` | `500` | Bootstrap resamples for confidence intervals |
| `[runner]` | `confidence_level` | `0.95` | Confidence interval level |
| `[allocator]` | `track` | `false` | Toggle heap allocation tracking |
| `[output]` | `format` | `"human"` | Default report output format |
| `[output]` | `directory` | `"target/fluxbench"` | Output directory for saved artifacts |
| `[output]` | `save_baseline` | `true` | Save baseline JSON after run |
| `[ci]` | `regression_threshold` | `15.0` | Allowed regression percentage |
| `[ci]` | `github_annotations` | `true` | Emit GitHub workflow annotations |
| `[ci]` | `fail_on_critical` | `true` | Exit non-zero on critical verification failure |
