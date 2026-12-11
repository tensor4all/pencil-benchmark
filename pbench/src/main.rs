//! `pbench` is the `campaign-toolkit` timing-v2 and `T0` gate binary for `tensor4all/pencil-rs`.
//!
//! Subcommands:
//! * `info [--threads N]` prints key=value binary, `pencil-rs` commit, and runtime metadata.
//! * `verify --threads N --n LIST [--batch LIST] [--dtype LIST] [--family LIST] [--regime R] [--rows LIST] [--csv PATH]`
//!   runs untimed numerical (forward-kernel + roundtrip) and steady-state allocation verification
//!   and prints `all comparisons within tolerance`.
//! * `run --threads N --n LIST [--batch LIST] [--dtype LIST] [--family LIST] [--regime R] [--rows LIST] [--reps M] [--prime-ms MS] [--rotate-rows K] [--statistic median] --csv PATH`
//!   runs timed measurements and writes a timing-v2 CSV plus its `<csv>.affinity` sidecar.
//! * `gates --threads N --n LIST [--batch LIST] [--dtype LIST] [--family LIST] [--regime R] [--rows LIST] --out PATH`
//!   records plan construction time, independent forward-first and inverse-first allocations,
//!   steady-state allocations, and across-rank maximum peak Rust-owned live bytes as JSON.

#![deny(unsafe_op_in_unsafe_fn)]

mod alloc_counter;
mod distributed;
mod dl_owner;
mod local;

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

use mpi::collective::{CommunicatorCollectives, Root, SystemOperation};
use mpi::topology::{Communicator, SimpleCommunicator};
use num_complex::Complex;

/// Measured `c2c_nd_inplace` backend compiled in, as `pbench-launch info` reports it.
pub const MEASURED_API: &str = if cfg!(measured_tenferro) {
    "tenferro"
} else {
    "t0-local"
};

#[derive(Clone, Copy, Debug)]
pub enum Mode {
    Verify,
    Run { prime_ms: u64, reps: usize },
    Gates,
}

#[derive(Clone, Debug)]
pub struct GateMetrics {
    pub plan_ms: f64,
    pub first_exec_ms: f64,
    pub fwd_first_by_rank: Vec<usize>,
    pub fwd_steady_by_rank: Vec<usize>,
    pub post_fwd_inv_first_by_rank: Vec<usize>,
    pub post_fwd_inv_steady_by_rank: Vec<usize>,
    pub inv_first_independent: bool,
    pub inv_first_by_rank: Option<Vec<usize>>,
    pub post_inv_fwd_first_by_rank: Option<Vec<usize>>,
    pub inv_steady_by_rank: Vec<usize>,
    pub post_inv_fwd_steady_by_rank: Option<Vec<usize>>,
    pub fwd_first_bytes_by_rank: Vec<usize>,
    pub fwd_steady_bytes_by_rank: Vec<usize>,
    pub post_fwd_inv_first_bytes_by_rank: Vec<usize>,
    pub post_fwd_inv_steady_bytes_by_rank: Vec<usize>,
    pub inv_first_bytes_by_rank: Option<Vec<usize>>,
    pub post_inv_fwd_first_bytes_by_rank: Option<Vec<usize>>,
    pub inv_steady_bytes_by_rank: Vec<usize>,
    pub post_inv_fwd_steady_bytes_by_rank: Option<Vec<usize>>,
    pub transport_fwd_by_rank: Vec<usize>,
    pub transport_inv_by_rank: Vec<usize>,
    pub max_rank_peak_live_bytes: usize,
    /// Per-window, per-rank split of the empty `CpuEngine` the plan was handed. `None` for
    /// every cell that builds no engine, which then keeps the raw peak metric alone.
    pub cpu_engine_peak_windows: Option<CpuEnginePeakWindows>,
}

/// The empty-`CpuEngine` footprint of each peak window a cell measured, in rank order.
#[derive(Clone, Debug)]
pub struct CpuEnginePeakWindows {
    pub forward_first: Vec<alloc_counter::CpuEnginePeak>,
    /// `None` for a cell that measures one window (distributed in-place).
    pub inverse_first: Option<Vec<alloc_counter::CpuEnginePeak>>,
}

pub enum CellOutcome {
    Verified {
        steady_allocs: Option<usize>,
        steady_alloc_bytes: Option<usize>,
        inv_steady_allocs: Option<usize>,
        inv_steady_alloc_bytes: Option<usize>,
    },
    Skipped(String),
    Timed(Vec<f64>),
    Gates(Box<GateMetrics>),
}

#[derive(Clone, Copy, Debug)]
pub struct ShapeSpec {
    pub d0: usize,
    pub d1: Option<usize>,
    pub d2: Option<usize>,
}

impl ShapeSpec {
    pub fn parse(text: &str) -> Result<Self, String> {
        let parts: Vec<&str> = text.split('x').collect();
        let parse_u = |s: &str| {
            s.parse::<usize>()
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("invalid positive shape extent in {text:?}"))
        };
        match parts.as_slice() {
            [a] => Ok(Self {
                d0: parse_u(a)?,
                d1: None,
                d2: None,
            }),
            [a, b] => Ok(Self {
                d0: parse_u(a)?,
                d1: Some(parse_u(b)?),
                d2: None,
            }),
            [a, b, c] => Ok(Self {
                d0: parse_u(a)?,
                d1: Some(parse_u(b)?),
                d2: Some(parse_u(c)?),
            }),
            _ => Err(format!("unsupported shape {text:?}")),
        }
    }

    pub fn dims3(self) -> Result<[usize; 3], String> {
        match (self.d1, self.d2) {
            (Some(b), Some(c)) => Ok([self.d0, b, c]),
            _ => Err(format!("expected 3D MxKxN shape, got {self:?}")),
        }
    }

    /// Matches `campaign_toolkit.timing_evidence.expected_cells` (`dims = shape.split('x')`):
    /// 1D `N` -> `m=N, n=N, k=""`; 2D `MxN` -> `m=M, n=N, k=""`; 3D `MxKxN` -> `m=M, k=K, n=N`.
    pub fn csv_mnk(self) -> (String, String, String) {
        match (self.d1, self.d2) {
            (None, None) => (self.d0.to_string(), self.d0.to_string(), String::new()),
            (Some(n), None) => (self.d0.to_string(), n.to_string(), String::new()),
            (Some(k), Some(n)) => (self.d0.to_string(), n.to_string(), k.to_string()),
            (None, Some(_)) => unreachable!(),
        }
    }
}

pub trait BenchScalar: Copy + PartialEq + 'static {
    fn zero_r() -> Self;
    fn zero_c() -> Complex<Self>;
    fn from_f64(v: f64) -> Self;
    fn to_f64(v: Self) -> f64;
    fn tol() -> f64;
    fn mode_tol() -> f64;
    fn sample_real(idx: usize) -> Self;
    fn sample_complex(idx: usize) -> Complex<Self>;

    fn check_real_fn(
        label: &str,
        actual: &[Self],
        expected_len: usize,
        expected_at: impl Fn(usize) -> Self,
        scale: usize,
    ) -> Result<(), String> {
        if actual.len() != expected_len {
            return Err(format!(
                "MISMATCH {label}: length {} != {}",
                actual.len(),
                expected_len
            ));
        }
        let mut max_err = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for (idx, &a) in actual.iter().enumerate() {
            let av = Self::to_f64(a);
            let ev = Self::to_f64(expected_at(idx));
            if !av.is_finite() || !ev.is_finite() {
                return Err(format!("MISMATCH {label}: non-finite value at index {idx}"));
            }
            let err = (av - ev).abs();
            max_err = max_err.max(err);
            max_ref = max_ref.max(ev.abs());
        }
        let limit = Self::tol() * (1.0 + scale as f64).sqrt() * (1.0 + max_ref);
        if max_err > limit {
            return Err(format!(
                "MISMATCH {label}: max_err={max_err:e} > limit={limit:e}"
            ));
        }
        Ok(())
    }

    fn check_complex_fn(
        label: &str,
        actual: &[Complex<Self>],
        expected_len: usize,
        expected_at: impl Fn(usize) -> Complex<Self>,
        scale: usize,
    ) -> Result<(), String> {
        if actual.len() != expected_len {
            return Err(format!(
                "MISMATCH {label}: length {} != {}",
                actual.len(),
                expected_len
            ));
        }
        let mut max_err = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for (idx, a) in actual.iter().enumerate() {
            let e = expected_at(idx);
            let (ar, ai) = (Self::to_f64(a.re), Self::to_f64(a.im));
            let (er, ei) = (Self::to_f64(e.re), Self::to_f64(e.im));
            if !ar.is_finite() || !ai.is_finite() || !er.is_finite() || !ei.is_finite() {
                return Err(format!(
                    "MISMATCH {label}: non-finite complex value at index {idx}"
                ));
            }
            let err = (ar - er).abs().max((ai - ei).abs());
            max_err = max_err.max(err);
            max_ref = max_ref.max(er.abs().max(ei.abs()));
        }
        let limit = Self::tol() * (1.0 + scale as f64).sqrt() * (1.0 + max_ref);
        if max_err > limit {
            return Err(format!(
                "MISMATCH {label}: max_err={max_err:e} > limit={limit:e}"
            ));
        }
        Ok(())
    }
}

impl BenchScalar for f32 {
    fn zero_r() -> Self {
        0.0
    }
    fn zero_c() -> Complex<Self> {
        Complex::new(0.0, 0.0)
    }
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64(v: Self) -> f64 {
        v as f64
    }
    fn tol() -> f64 {
        2e-4
    }
    fn mode_tol() -> f64 {
        2e-6
    }
    fn sample_real(idx: usize) -> Self {
        let t = (idx as f64) + 1.0;
        ((t * 0.618_033_988_75).sin() + 0.35 * (t * 0.271_828_18).cos()) as f32
    }
    fn sample_complex(idx: usize) -> Complex<Self> {
        let t = (idx as f64) + 1.0;
        Complex::new(
            ((t * 0.71).sin() + 0.25 * (t * 0.19).cos()) as f32,
            ((t * 0.37).cos() - 0.15 * (t * 0.53).sin()) as f32,
        )
    }
}

impl BenchScalar for f64 {
    fn zero_r() -> Self {
        0.0
    }
    fn zero_c() -> Complex<Self> {
        Complex::new(0.0, 0.0)
    }
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64(v: Self) -> f64 {
        v
    }
    fn tol() -> f64 {
        2e-11
    }
    fn mode_tol() -> f64 {
        2e-13
    }
    fn sample_real(idx: usize) -> Self {
        let t = (idx as f64) + 1.0;
        (t * 0.618_033_988_75).sin() + 0.35 * (t * 0.271_828_18).cos()
    }
    fn sample_complex(idx: usize) -> Complex<Self> {
        let t = (idx as f64) + 1.0;
        Complex::new(
            (t * 0.71).sin() + 0.25 * (t * 0.19).cos(),
            (t * 0.37).cos() - 0.15 * (t * 0.53).sin(),
        )
    }
}

#[derive(Default)]
struct CliArgs {
    threads: usize,
    shapes: Vec<ShapeSpec>,
    batches: Vec<usize>,
    dtypes: Vec<String>,
    families: Vec<String>,
    regime: String,
    rows: Vec<String>,
    reps: usize,
    prime_ms: u64,
    rotate_rows: usize,
    csv_path: Option<String>,
    out_path: Option<String>,
}

fn split_csv(text: &str) -> Vec<String> {
    text.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn parse_cli(args: &[String]) -> Result<CliArgs, String> {
    let mut out = CliArgs {
        threads: 1,
        batches: vec![1],
        dtypes: vec!["f64".to_string()],
        rows: vec!["rustfft".to_string()],
        reps: 7,
        prime_ms: 250,
        rotate_rows: 0,
        ..CliArgs::default()
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: &mut usize| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--threads" => {
                out.threads = next(&mut i)?
                    .parse::<usize>()
                    .map_err(|_| "invalid --threads")?;
            }
            "--n" => {
                out.shapes = split_csv(next(&mut i)?)
                    .iter()
                    .map(|s| ShapeSpec::parse(s))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--batch" => {
                out.batches = split_csv(next(&mut i)?)
                    .iter()
                    .map(|s| {
                        s.parse::<usize>()
                            .map_err(|_| format!("invalid batch {s:?}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--dtype" => out.dtypes = split_csv(next(&mut i)?),
            "--family" => out.families = split_csv(next(&mut i)?),
            "--regime" => out.regime = next(&mut i)?.to_string(),
            "--rows" => out.rows = split_csv(next(&mut i)?),
            "--reps" => {
                out.reps = next(&mut i)?
                    .parse::<usize>()
                    .ok()
                    .filter(|&r| r >= 1)
                    .ok_or("--reps must be an integer >= 1")?;
            }
            "--prime-ms" => {
                out.prime_ms = next(&mut i)?
                    .parse::<u64>()
                    .map_err(|_| "invalid --prime-ms")?;
            }
            "--rotate-rows" => {
                out.rotate_rows = next(&mut i)?
                    .parse::<usize>()
                    .map_err(|_| "invalid --rotate-rows")?;
            }
            "--statistic" => {
                let stat = next(&mut i)?;
                if stat != "median" {
                    return Err(format!(
                        "unsupported --statistic {stat:?}; only \"median\" is supported"
                    ));
                }
            }
            "--cell-timeout" => {
                let _ = next(&mut i)?;
            }
            "--csv" => out.csv_path = Some(next(&mut i)?.to_string()),
            "--out" => out.out_path = Some(next(&mut i)?.to_string()),
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 1;
    }
    if out.shapes.is_empty() {
        return Err("--n is required".to_string());
    }
    if out.families.is_empty() {
        return Err("--family is required".to_string());
    }
    if out.regime.is_empty() {
        out.regime = "default".to_string();
    }
    Ok(out)
}

fn read_cpus_allowed_list() -> String {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
                return rest.trim().to_string();
            }
        }
    }
    "unpinned".to_string()
}

fn verify_collective_cpus_allowed(world: &SimpleCommunicator) -> Result<String, String> {
    let local = read_cpus_allowed_list();
    let rank = world.rank();
    let root = world.process_at_rank(0);
    let mut len = if rank == 0 { local.len() as u64 } else { 0 };
    root.broadcast_into(&mut len);
    let mut buf = if rank == 0 {
        local.as_bytes().to_vec()
    } else {
        vec![0_u8; len as usize]
    };
    root.broadcast_into(buf.as_mut_slice());
    let rank0_cpus = String::from_utf8(buf).map_err(|e| e.to_string())?;
    let local_matches = u8::from(local == rank0_cpus);
    let mut all_match = 1_u8;
    world.all_reduce_into(&local_matches, &mut all_match, SystemOperation::min());
    if all_match == 0 {
        return Err(format!(
            "MPI rank {rank} observed Cpus_allowed_list={local:?}, rank 0 observed {rank0_cpus:?}"
        ));
    }
    Ok(rank0_cpus)
}

fn write_affinity_sidecar(csv_path: &str, observed: &str) -> Result<(), String> {
    let placement = std::env::var("PINNED_PLACEMENT").unwrap_or_else(|_| "declared".to_string());
    let sidecar = format!("{csv_path}.affinity");
    let mut f = File::create(&sidecar).map_err(|e| format!("create {sidecar}: {e}"))?;
    writeln!(f, "observed_cpus: {observed}").map_err(|e| e.to_string())?;
    writeln!(f, "placement: {placement}").map_err(|e| e.to_string())?;
    Ok(())
}

fn csv_escape(text: &str) -> String {
    if text.contains([',', '"', '\n']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

fn median_of(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

struct CsvRecord {
    regime: String,
    family: String,
    dtype: String,
    m: String,
    n: String,
    k: String,
    batch: usize,
    row: String,
    threads: usize,
    outcome: CellOutcome,
}

type SuiteOutputs = (Vec<CsvRecord>, Vec<(String, GateMetrics)>);

fn canonical_gate_cell_key(
    regime: &str,
    family: &str,
    dtype: &str,
    shape: ShapeSpec,
    batch: usize,
    row: &str,
    threads: usize,
) -> String {
    let (m, n, k) = shape.csv_mnk();
    format!("{regime}/{family}/{dtype}//{m}/{n}/{k}/{batch}/{row}/{threads}")
}

fn ensure_parent_dir(path: &str) -> Result<(), String> {
    if let Some(parent) = Path::new(path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn write_csv_records(path: &str, records: &[CsvRecord], observed_cpus: &str) -> Result<(), String> {
    ensure_parent_dir(path)?;
    let mut f = File::create(path).map_err(|e| format!("create {path}: {e}"))?;
    writeln!(
        f,
        "regime,family,dtype,order,m,n,k,batch,row,threads,total_ms,per_item_us,status,note,samples_ms,rayon_threads,vendor_threads,verify_steady_allocs,verify_steady_alloc_bytes,verify_inv_steady_allocs,verify_inv_steady_alloc_bytes"
    )
    .map_err(|e| e.to_string())?;

    for rec in records {
        let (
            total_ms,
            per_item_us,
            status,
            note,
            samples_json,
            verify_allocs,
            verify_alloc_bytes,
            verify_inv_allocs,
            verify_inv_alloc_bytes,
        ) = match &rec.outcome {
            CellOutcome::Verified {
                steady_allocs,
                steady_alloc_bytes,
                inv_steady_allocs,
                inv_steady_alloc_bytes,
            } => (
                "0.000000".to_string(),
                "0.000000".to_string(),
                "ok",
                String::new(),
                String::new(),
                steady_allocs.map_or_else(String::new, |v| v.to_string()),
                steady_alloc_bytes.map_or_else(String::new, |v| v.to_string()),
                inv_steady_allocs.map_or_else(String::new, |v| v.to_string()),
                inv_steady_alloc_bytes.map_or_else(String::new, |v| v.to_string()),
            ),
            CellOutcome::Skipped(reason) => (
                String::new(),
                String::new(),
                "skipped",
                reason.clone(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
            ),
            CellOutcome::Timed(samples) => {
                let med = median_of(samples);
                let per_item = med * 1000.0 / (rec.batch as f64);
                let formatted: Vec<String> = samples.iter().map(|v| format!("{v:.9}")).collect();
                let json_list = format!("[{}]", formatted.join(","));
                (
                    format!("{med:.9}"),
                    format!("{per_item:.9}"),
                    "ok",
                    String::new(),
                    json_list,
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                )
            }
            CellOutcome::Gates(_) => unreachable!(),
        };
        writeln!(
            f,
            "{},{},{},,{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            csv_escape(&rec.regime),
            csv_escape(&rec.family),
            csv_escape(&rec.dtype),
            rec.m,
            rec.n,
            rec.k,
            rec.batch,
            csv_escape(&rec.row),
            rec.threads,
            total_ms,
            per_item_us,
            status,
            csv_escape(&note),
            csv_escape(&samples_json),
            rec.threads,
            rec.threads,
            verify_allocs,
            verify_alloc_bytes,
            verify_inv_allocs,
            verify_inv_alloc_bytes,
        )
        .map_err(|e| e.to_string())?;
    }
    write_affinity_sidecar(path, observed_cpus)
}

fn vec_usize_json(v: &[usize]) -> String {
    let items: Vec<String> = v.iter().map(ToString::to_string).collect();
    format!("[{}]", items.join(","))
}

fn cpu_engine_peak_json(v: &[alloc_counter::CpuEnginePeak]) -> String {
    let items: Vec<String> = v
        .iter()
        .map(|p| {
            format!(
                "{{\"constructor_peak_bytes\": {}, \"constructor_retained_bytes\": {}, \"after_constructor_peak_bytes\": {}, \"before_plan_ready_peak_bytes\": {}, \"fftw_install_retained_bytes\": {}}}",
                p.constructor_peak_bytes, p.constructor_retained_bytes, p.after_constructor_peak_bytes,
                p.before_plan_ready_peak_bytes, p.fftw_install_retained_bytes
            )
        })
        .collect();
    format!("[{}]", items.join(", "))
}

fn cpu_engine_peak_windows_json(w: Option<&CpuEnginePeakWindows>) -> String {
    match w {
        None => "null".to_string(),
        Some(w) => format!(
            "{{\"forward_first\": {}, \"inverse_first\": {}}}",
            cpu_engine_peak_json(&w.forward_first),
            w.inverse_first
                .as_deref()
                .map_or_else(|| "null".to_string(), cpu_engine_peak_json)
        ),
    }
}

fn opt_vec_usize_json(v: Option<&[usize]>) -> String {
    v.map_or_else(|| "null".to_string(), vec_usize_json)
}

fn write_gates_json(
    path: &str,
    observed_cpus: &str,
    entries: &[(String, GateMetrics)],
) -> Result<(), String> {
    ensure_parent_dir(path)?;
    let lib_rev = option_env!("PBENCH_PENCIL_REV").unwrap_or("unknown");
    let lib_dirty = option_env!("PBENCH_PENCIL_DIRTY") == Some("true");
    let mut f = File::create(path).map_err(|e| format!("create {path}: {e}"))?;
    writeln!(f, "{{").map_err(|e| e.to_string())?;
    writeln!(
        f,
        "  \"library_commit\": \"{}\",",
        lib_rev.replace('"', "\\\"")
    )
    .map_err(|e| e.to_string())?;
    writeln!(f, "  \"library_dirty\": {lib_dirty},").map_err(|e| e.to_string())?;
    writeln!(
        f,
        "  \"observed_cpus\": \"{}\",",
        observed_cpus.replace('"', "\\\"")
    )
    .map_err(|e| e.to_string())?;
    writeln!(f, "  \"cells\": {{").map_err(|e| e.to_string())?;
    for (idx, (key, g)) in entries.iter().enumerate() {
        let comma = if idx + 1 == entries.len() { "" } else { "," };
        writeln!(
            f,
            "    \"{}\": {{\"plan_ms\": {:.6}, \"first_exec_ms\": {:.6}, \"fwd_first_by_rank\": {}, \"fwd_steady_by_rank\": {}, \"post_fwd_inv_first_by_rank\": {}, \"post_fwd_inv_steady_by_rank\": {}, \"inv_first_independent\": {}, \"inv_first_by_rank\": {}, \"post_inv_fwd_first_by_rank\": {}, \"inv_steady_by_rank\": {}, \"post_inv_fwd_steady_by_rank\": {}, \"fwd_first_bytes_by_rank\": {}, \"fwd_steady_bytes_by_rank\": {}, \"post_fwd_inv_first_bytes_by_rank\": {}, \"post_fwd_inv_steady_bytes_by_rank\": {}, \"inv_first_bytes_by_rank\": {}, \"post_inv_fwd_first_bytes_by_rank\": {}, \"inv_steady_bytes_by_rank\": {}, \"post_inv_fwd_steady_bytes_by_rank\": {}, \"transport_fwd_by_rank\": {}, \"transport_inv_by_rank\": {}, \"max_rank_peak_live_bytes\": {}, \"cpu_engine_peak_windows\": {}}}{}",
            key.replace('"', "\\\""),
            g.plan_ms,
            g.first_exec_ms,
            vec_usize_json(&g.fwd_first_by_rank),
            vec_usize_json(&g.fwd_steady_by_rank),
            vec_usize_json(&g.post_fwd_inv_first_by_rank),
            vec_usize_json(&g.post_fwd_inv_steady_by_rank),
            g.inv_first_independent,
            opt_vec_usize_json(g.inv_first_by_rank.as_deref()),
            opt_vec_usize_json(g.post_inv_fwd_first_by_rank.as_deref()),
            vec_usize_json(&g.inv_steady_by_rank),
            opt_vec_usize_json(g.post_inv_fwd_steady_by_rank.as_deref()),
            vec_usize_json(&g.fwd_first_bytes_by_rank),
            vec_usize_json(&g.fwd_steady_bytes_by_rank),
            vec_usize_json(&g.post_fwd_inv_first_bytes_by_rank),
            vec_usize_json(&g.post_fwd_inv_steady_bytes_by_rank),
            opt_vec_usize_json(g.inv_first_bytes_by_rank.as_deref()),
            opt_vec_usize_json(g.post_inv_fwd_first_bytes_by_rank.as_deref()),
            vec_usize_json(&g.inv_steady_bytes_by_rank),
            opt_vec_usize_json(g.post_inv_fwd_steady_bytes_by_rank.as_deref()),
            vec_usize_json(&g.transport_fwd_by_rank),
            vec_usize_json(&g.transport_inv_by_rank),
            g.max_rank_peak_live_bytes,
            cpu_engine_peak_windows_json(g.cpu_engine_peak_windows.as_ref()),
            comma
        )
        .map_err(|e| e.to_string())?;
    }
    writeln!(f, "  }}").map_err(|e| e.to_string())?;
    writeln!(f, "}}").map_err(|e| e.to_string())?;
    Ok(())
}

fn rotated_rows(rows: &[String], rot: usize) -> Vec<String> {
    if rows.is_empty() {
        return Vec::new();
    }
    let r = rot % rows.len();
    rows[r..].iter().chain(rows[..r].iter()).cloned().collect()
}

fn execute_suite(subcmd: &str, cli: CliArgs) -> Result<(), String> {
    let mode = match subcmd {
        "verify" => Mode::Verify,
        "run" => {
            if cli.csv_path.is_none() {
                return Err("run requires --csv PATH".to_string());
            }
            Mode::Run {
                prime_ms: cli.prime_ms,
                reps: cli.reps,
            }
        }
        "gates" => {
            if cli.out_path.is_none() {
                return Err("gates requires --out PATH".to_string());
            }
            Mode::Gates
        }
        _ => unreachable!(),
    };

    let rows = rotated_rows(&cli.rows, if subcmd == "run" { cli.rotate_rows } else { 0 });
    let is_dist = cli.regime.starts_with("dist");
    // Fail closed before MPI starts and before any provider is loaded.
    #[cfg(measured_tenferro)]
    if is_dist {
        distributed::reject_mixed_native_split(&cli.families, &rows)?;
    }
    let need_local_mpi = !is_dist && cli.families.iter().any(|f| f == "local_transpose");
    let universe = if is_dist || need_local_mpi {
        Some(mpi::initialize().ok_or("MPI must not already be initialized")?)
    } else {
        None
    };

    if is_dist {
        let world = universe.as_ref().expect("MPI initialized").world();
        let rank = world.rank();
        let observed_cpus = verify_collective_cpus_allowed(&world)?;
        let local_fftw = u8::from(distributed::fftw_available());
        let mut min_fftw = 1_u8;
        world.all_reduce_into(&local_fftw, &mut min_fftw, SystemOperation::min());
        let fftw_ok = min_fftw == 1;

        let result = (|| -> Result<SuiteOutputs, String> {
            let topology = distributed::make_topology_2d(&world, cli.threads)?;
            let mut records = Vec::new();
            let mut gates = Vec::new();
            for &shape in &cli.shapes {
                for &batch in &cli.batches {
                    for dtype in &cli.dtypes {
                        for family in &cli.families {
                            for row in &rows {
                                let spec = distributed::DistCellSpec {
                                    fftw_ok,
                                    family,
                                    row,
                                    shape,
                                    batch,
                                    mode,
                                };
                                let outcome = match dtype.as_str() {
                                    "f32" | "float32" => distributed::run_distributed_cell::<f32>(
                                        &world, &topology, spec,
                                    )?,
                                    "f64" | "float64" => distributed::run_distributed_cell::<f64>(
                                        &world, &topology, spec,
                                    )?,
                                    other => return Err(format!("unsupported dtype {other:?}")),
                                };
                                if let CellOutcome::Gates(g) = outcome {
                                    let key = canonical_gate_cell_key(
                                        &cli.regime,
                                        family,
                                        dtype,
                                        shape,
                                        batch,
                                        row,
                                        cli.threads,
                                    );
                                    gates.push((key, *g));
                                } else {
                                    let (m, n, k) = shape.csv_mnk();
                                    records.push(CsvRecord {
                                        regime: cli.regime.clone(),
                                        family: family.clone(),
                                        dtype: dtype.clone(),
                                        m,
                                        n,
                                        k,
                                        batch,
                                        row: row.clone(),
                                        threads: cli.threads,
                                        outcome,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            Ok((records, gates))
        })();

        let (records, gates) = result?;
        let io_res: Result<(), String> = if rank == 0 {
            (|| {
                if let Some(csv_path) = &cli.csv_path {
                    write_csv_records(csv_path, &records, &observed_cpus)?;
                }
                if let Some(out_path) = &cli.out_path {
                    write_gates_json(out_path, &observed_cpus, &gates)?;
                }
                if matches!(mode, Mode::Verify) {
                    let mut out = std::io::stdout().lock();
                    writeln!(
                        out,
                        "verified {} distributed cell(s) across {} MPI rank(s): all comparisons within tolerance",
                        records.len(),
                        cli.threads
                    )
                    .map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                }
                Ok(())
            })()
        } else {
            Ok(())
        };
        let mut io_ok = u8::from(io_res.is_ok());
        world.process_at_rank(0).broadcast_into(&mut io_ok);
        if io_ok == 0 {
            return Err(io_res
                .err()
                .unwrap_or_else(|| "rank 0 failed writing output".to_string()));
        }
        world.barrier();
        return Ok(());
    }

    if cli.threads != 1 {
        return Err(format!(
            "local regime {:?} requires --threads 1, got {}",
            cli.regime, cli.threads
        ));
    }
    let local_world = universe.as_ref().map(mpi::environment::Universe::world);
    let observed_cpus = read_cpus_allowed_list();
    let mut records = Vec::new();
    let mut gates = Vec::new();
    for &shape in &cli.shapes {
        for &batch in &cli.batches {
            for dtype in &cli.dtypes {
                for family in &cli.families {
                    for row in &rows {
                        let outcome = match dtype.as_str() {
                            "f32" | "float32" => local::run_local_cell::<f32>(
                                local_world.as_ref(),
                                family,
                                row,
                                shape,
                                batch,
                                mode,
                            )?,
                            "f64" | "float64" => local::run_local_cell::<f64>(
                                local_world.as_ref(),
                                family,
                                row,
                                shape,
                                batch,
                                mode,
                            )?,
                            other => return Err(format!("unsupported dtype {other:?}")),
                        };
                        if let CellOutcome::Gates(g) = outcome {
                            let key = canonical_gate_cell_key(
                                &cli.regime,
                                family,
                                dtype,
                                shape,
                                batch,
                                row,
                                1,
                            );
                            gates.push((key, *g));
                        } else {
                            let (m, n, k) = shape.csv_mnk();
                            records.push(CsvRecord {
                                regime: cli.regime.clone(),
                                family: family.clone(),
                                dtype: dtype.clone(),
                                m,
                                n,
                                k,
                                batch,
                                row: row.clone(),
                                threads: 1,
                                outcome,
                            });
                        }
                    }
                }
            }
        }
    }
    if matches!(mode, Mode::Verify) {
        type NdVerifyTuple = (String, usize, usize, usize, usize);
        type NdVerifyGroups =
            std::collections::BTreeMap<(String, usize, String), Vec<NdVerifyTuple>>;
        let mut nd_groups = NdVerifyGroups::new();
        for rec in &records {
            if let (
                "c2c_nd_inplace",
                CellOutcome::Verified {
                    steady_allocs: Some(allocs),
                    steady_alloc_bytes: Some(alloc_bytes),
                    inv_steady_allocs: Some(inv_allocs),
                    inv_steady_alloc_bytes: Some(inv_alloc_bytes),
                },
            ) = (rec.family.as_str(), &rec.outcome)
            {
                let shape_tag = format!("{}x{}x{}", rec.m, rec.k, rec.n);
                nd_groups
                    .entry((rec.dtype.clone(), rec.batch, rec.row.clone()))
                    .or_default()
                    .push((
                        shape_tag,
                        *allocs,
                        *alloc_bytes,
                        *inv_allocs,
                        *inv_alloc_bytes,
                    ));
            }
        }
        for ((dtype, batch, row), entries) in nd_groups {
            if entries.len() >= 2 {
                let series_constant = |pick: fn(&NdVerifyTuple) -> usize| -> bool {
                    let lo = entries.iter().map(pick).min().unwrap_or(0);
                    let hi = entries.iter().map(pick).max().unwrap_or(0);
                    lo == hi
                };
                if !series_constant(|x| x.1)
                    || !series_constant(|x| x.2)
                    || !series_constant(|x| x.3)
                    || !series_constant(|x| x.4)
                {
                    return Err(format!(
                        "c2c_nd_inplace steady-state verify allocations scaled with shape for ({dtype}, batch={batch}, row={row}): {entries:?}"
                    ));
                }
            }
        }
    }
    if let Some(csv_path) = &cli.csv_path {
        write_csv_records(csv_path, &records, &observed_cpus)?;
    }
    if let Some(out_path) = &cli.out_path {
        write_gates_json(out_path, &observed_cpus, &gates)?;
    }
    if matches!(mode, Mode::Verify) {
        println!(
            "verified {} local cell(s): all comparisons within tolerance",
            records.len()
        );
    }
    Ok(())
}

fn sha256_bytes(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0_u32; 64];
        for (i, &word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (acc, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *acc = acc.wrapping_add(v);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(subcmd) = argv.first().map(String::as_str) else {
        eprintln!("usage: pbench <info|verify|run|gates> [options]");
        return ExitCode::from(2);
    };
    match subcmd {
        "info" => {
            let mpi_ver = mpi::environment::library_version()
                .unwrap_or_else(|_| "unknown".to_string())
                .lines()
                .next()
                .unwrap_or("unknown")
                .trim()
                .to_string();
            let (fftw_f64, has_f64) = match pencil_fftw::runtime_version::<f64>() {
                Ok(v) => (v, true),
                Err(_) => ("unavailable".to_string(), false),
            };
            let (fftw_f32, has_f32) = match pencil_fftw::runtime_version::<f32>() {
                Ok(v) => (v, true),
                Err(_) => ("unavailable".to_string(), false),
            };
            let mpi_sha = dl_owner::sha256_of_global_symbol(c"MPI_Get_library_version")
                .unwrap_or_else(|| "unknown".to_string());
            let fftw_f64_sha = if has_f64 {
                dl_owner::sha256_of_resident_lib_symbol(
                    &[c"libfftw3.so.3", c"libfftw3.3.dylib", c"libfftw3.dylib"],
                    c"fftw_version",
                )
                .unwrap_or_else(|| "unknown".to_string())
            } else {
                "unavailable".to_string()
            };
            let fftw_f32_sha = if has_f32 {
                dl_owner::sha256_of_resident_lib_symbol(
                    &[c"libfftw3f.so.3", c"libfftw3f.3.dylib", c"libfftw3f.dylib"],
                    c"fftwf_version",
                )
                .unwrap_or_else(|| "unknown".to_string())
            } else {
                "unavailable".to_string()
            };
            let fftw_ok = has_f64 && has_f32;
            println!("vendor.name=none");
            println!("vendor.linkage=none");
            println!("fftw.available={fftw_ok}");
            println!("fftw.f64_version={}", fftw_f64.trim_matches('\0').trim());
            println!("fftw.f64_sha256={fftw_f64_sha}");
            println!("fftw.f32_version={}", fftw_f32.trim_matches('\0').trim());
            println!("fftw.f32_sha256={fftw_f32_sha}");
            println!("mpi.library_version={}", mpi_ver.trim_matches('\0').trim());
            println!("mpi.library_sha256={mpi_sha}");
            println!(
                "pencil.commit={}",
                option_env!("PBENCH_PENCIL_REV").unwrap_or("unknown")
            );
            println!(
                "pencil.dirty={}",
                option_env!("PBENCH_PENCIL_DIRTY").unwrap_or("unknown")
            );
            println!(
                "build.profile={}",
                option_env!("PBENCH_BUILD_PROFILE").unwrap_or("unknown")
            );
            println!(
                "build.rustc={}",
                option_env!("PBENCH_RUSTC_VERSION").unwrap_or("unknown")
            );
            println!(
                "build.codegen_sha256={}",
                option_env!("PBENCH_CODEGEN_SHA256").unwrap_or("unknown")
            );
            println!("build.measured_api={MEASURED_API}");
            ExitCode::SUCCESS
        }
        "verify" | "run" | "gates" => {
            match parse_cli(&argv[1..]).and_then(|c| execute_suite(subcmd, c)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(msg) => {
                    eprintln!("pbench {subcmd} error: {msg}");
                    ExitCode::from(1)
                }
            }
        }
        other => {
            eprintln!("unknown subcommand {other:?}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_csv_mnk_matches_campaign_toolkit_timing_evidence() {
        assert_eq!(
            ShapeSpec::parse("64").unwrap().csv_mnk(),
            ("64".into(), "64".into(), "".into())
        );
        assert_eq!(
            ShapeSpec::parse("16x24").unwrap().csv_mnk(),
            ("16".into(), "24".into(), "".into())
        );
        assert_eq!(
            ShapeSpec::parse("1x24x32").unwrap().csv_mnk(),
            ("1".into(), "32".into(), "24".into())
        );
    }

    #[test]
    fn runtime_symbol_addr_identifies_live_mpi_and_fftw_owners() {
        let _ = mpi::environment::library_version();
        let has_f64 = pencil_fftw::runtime_version::<f64>().is_ok();
        let has_f32 = pencil_fftw::runtime_version::<f32>().is_ok();
        let mpi_sha = dl_owner::sha256_of_global_symbol(c"MPI_Get_library_version");
        assert!(mpi_sha.is_some_and(|s| s.len() == 64));
        if has_f64 {
            assert!(
                dl_owner::sha256_of_resident_lib_symbol(
                    &[c"libfftw3.so.3", c"libfftw3.3.dylib", c"libfftw3.dylib"],
                    c"fftw_version",
                )
                .is_some_and(|s| s.len() == 64)
            );
        }
        if has_f32 {
            assert!(
                dl_owner::sha256_of_resident_lib_symbol(
                    &[c"libfftw3f.so.3", c"libfftw3f.3.dylib", c"libfftw3f.dylib"],
                    c"fftwf_version",
                )
                .is_some_and(|s| s.len() == 64)
            );
        }
        assert!(dl_owner::sha256_of_global_symbol(c"__pbench_nonexistent_sym__").is_none());
        #[cfg(target_os = "linux")]
        {
            let deleted =
                "7f0000000000-7f0000001000 r-xp 00000000 08:01 12345 /usr/lib/libfoo.so (deleted)";
            assert!(dl_owner::parse_proc_maps_entry(deleted, 0x7f00_0000_0100).is_none());
        }
    }

    #[test]
    fn sha256_matches_fips_180_4_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn row_rotation_cycles_cleanly() {
        let rows = vec!["rustfft".to_string(), "fftw".to_string()];
        assert_eq!(rotated_rows(&rows, 0), vec!["rustfft", "fftw"]);
        assert_eq!(rotated_rows(&rows, 1), vec!["fftw", "rustfft"]);
        assert_eq!(rotated_rows(&rows, 2), vec!["rustfft", "fftw"]);
    }

    #[test]
    fn numeric_checkers_reject_partial_nan() {
        let nan_re = [Complex::new(f64::NAN, 0.0)];
        let nan_im = [Complex::new(0.0, f64::NAN)];
        let nan_r = [f64::NAN];
        assert!(
            f64::check_complex_fn("re_nan", &nan_re, 1, |_| Complex::new(0.0, 0.0), 1).is_err()
        );
        assert!(
            f64::check_complex_fn("im_nan", &nan_im, 1, |_| Complex::new(0.0, 0.0), 1).is_err()
        );
        assert!(f64::check_real_fn("r_nan", &nan_r, 1, |_| 0.0, 1).is_err());
    }

    #[test]
    fn cli_rejects_zero_reps_and_non_median_statistic() {
        let mk = |extra: &[&str]| -> Vec<String> {
            let mut v = vec!["--n", "64", "--family", "c2c_1d"];
            v.extend_from_slice(extra);
            v.into_iter().map(ToOwned::to_owned).collect()
        };
        assert!(parse_cli(&mk(&["--reps", "0"])).is_err());
        assert!(parse_cli(&mk(&["--statistic", "best"])).is_err());
        assert!(parse_cli(&mk(&["--reps", "7", "--statistic", "median"])).is_ok());
    }
}
