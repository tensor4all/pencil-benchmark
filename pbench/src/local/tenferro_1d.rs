use num_complex::Complex;
use pencil_fft::{FftReal, R2rKind};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtOptions, FftExecutor, FftNorm, FftOptions, R2rNorm, R2rOptions};
use tenferro_tensor::{
    Dest, TensorScalar, TensorWrite, TypedTensorView, TypedTensorViewMut, TypedTensorWrite,
};

use super::{
    analytic_c2r_1d_inverse_real, analytic_c2r_1d_spec, check_c2c_1d_mode, check_dht_1d_mode,
    check_r2c_1d_mode, check_r2r_1d_mode, fill_analytic_c2r_1d_spec, measure_local_impl,
};
use crate::alloc_counter::{PeakWindow, serial_engine};
use crate::{BenchScalar, CellOutcome, Mode};

fn strides(shape: [usize; 2]) -> Result<[isize; 2], String> {
    Ok([
        1,
        isize::try_from(shape[0]).map_err(|_| "line length exceeds isize")?,
    ])
}

fn source<T: TensorScalar>(shape: [usize; 2], buf: &[T]) -> Result<TypedTensorView<'_, T>, String> {
    TypedTensorView::from_slice(shape, strides(shape)?, 0, buf).map_err(|e| e.to_string())
}

fn dest<T: TensorScalar>(
    shape: [usize; 2],
    buf: &mut [T],
) -> Result<Dest<TensorWrite<'_>>, String> {
    let view = TypedTensorViewMut::from_slice(shape, strides(shape)?, 0, buf)
        .map_err(|e| e.to_string())?;
    Ok(Dest::overwrite(
        TypedTensorWrite::from_view(view).into_tensor_write(),
    ))
}

struct Executor {
    engine: CpuEngine,
    fft: FftExecutor,
}

impl Executor {
    fn new(use_fftw: bool, window: Option<&mut PeakWindow>) -> Result<Self, String> {
        Ok(Self {
            engine: serial_engine(use_fftw, window).map_err(|e| e.to_string())?,
            fft: FftExecutor::default(),
        })
    }

    fn c2c<T: TensorScalar>(
        &mut self,
        shape: [usize; 2],
        inverse: bool,
        input: &[T],
        output: &mut [T],
    ) -> Result<(), String> {
        let options = FftOptions::default().axis(0).norm(FftNorm::Backward);
        let src = source(shape, input)?;
        let dst = dest(shape, output)?;
        if inverse {
            self.fft.ifft_into(&src, &options, &mut self.engine, dst)
        } else {
            self.fft.fft_into(&src, &options, &mut self.engine, dst)
        }
        .map_err(|e| e.to_string())
    }

    fn rfft<T: TensorScalar>(
        &mut self,
        shape: [usize; 2],
        input: &[T],
        output: &mut [Complex<T>],
    ) -> Result<(), String>
    where
        Complex<T>: TensorScalar,
    {
        let options = FftOptions::default().axis(0).norm(FftNorm::Backward);
        let dst = dest([shape[0] / 2 + 1, shape[1]], output)?;
        self.fft
            .rfft_into(&source(shape, input)?, &options, &mut self.engine, dst)
            .map_err(|e| e.to_string())
    }

    fn irfft<T: TensorScalar>(
        &mut self,
        shape: [usize; 2],
        input: &[Complex<T>],
        output: &mut [T],
    ) -> Result<(), String>
    where
        Complex<T>: TensorScalar,
    {
        let options = FftOptions::default()
            .axis(0)
            .n(Some(shape[0]))
            .norm(FftNorm::Backward);
        let src = source([shape[0] / 2 + 1, shape[1]], input)?;
        self.fft
            .irfft_into(&src, &options, &mut self.engine, dest(shape, output)?)
            .map_err(|e| e.to_string())
    }

    fn real<T: TensorScalar>(
        &mut self,
        shape: [usize; 2],
        kind: Option<R2rKind>,
        norm: R2rNorm,
        input: &[T],
        output: &mut [T],
    ) -> Result<(), String> {
        let src = source(shape, input)?;
        let dst = dest(shape, output)?;
        match kind {
            Some(kind) => {
                let options = R2rOptions::default().axis(0).kind(kind).norm(norm);
                self.fft.r2r_into(&src, &options, &mut self.engine, dst)
            }
            None => {
                let options = DhtOptions::default().axis(0).norm(norm);
                self.fft.dht_into(&src, &options, &mut self.engine, dst)
            }
        }
        .map_err(|e| e.to_string())
    }
}

struct Batch<T, U> {
    exec: Executor,
    src: Vec<T>,
    mid: Vec<U>,
    dst: Vec<T>,
}

fn seed<T>(data: &mut [T], sample: impl Fn(usize) -> T) {
    for (i, slot) in data.iter_mut().enumerate() {
        *slot = sample(i);
    }
}

fn measure<P>(
    mode: Mode,
    build: impl Fn(Option<&mut PeakWindow>) -> Result<P, String>,
    seed: impl Fn(&mut P, bool),
    forward: impl Fn(&mut P) -> Result<(), String>,
    check_forward: impl FnOnce(&P) -> Result<(), String>,
    inverse: impl Fn(&mut P) -> Result<(), String>,
    check_roundtrip: impl FnOnce(&P) -> Result<(), String>,
) -> Result<CellOutcome, String> {
    let prepare = |mut window: Option<&mut PeakWindow>, inverse_first| {
        let mut state = build(window.as_deref_mut())?;
        forward(&mut state)?;
        inverse(&mut state)?;
        if let Some(window) = window {
            window.record_plan_ready();
        }
        seed(&mut state, inverse_first);
        Ok(state)
    };
    measure_local_impl(
        (mode, true),
        |w| prepare(w, false),
        |w| prepare(w, true),
        &forward,
        check_forward,
        &inverse,
        check_roundtrip,
    )
}

pub(super) fn eval_c2c_1d<R: BenchScalar>(
    len: usize,
    batch: usize,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    Complex<R>: TensorScalar,
{
    let total = len.checked_mul(batch).ok_or("size overflow")?;
    let shape = [len, batch];
    measure(
        mode,
        |window| {
            let mut exec = Executor::new(use_fftw, window)?;
            // The pinned scratch pool discards capacity-one buffers. Seed a larger
            // slot before warming the exact length-one operation in each affected arm.
            if use_fftw && len == 1 {
                let mut line = [R::zero_c(); 2];
                let mut mid = line;
                exec.c2c([2, 1], false, &line, &mut mid)?;
                exec.c2c([2, 1], true, &mid, &mut line)?;
            }
            Ok(Batch {
                exec,
                src: vec![R::zero_c(); total],
                mid: vec![R::zero_c(); total],
                dst: vec![R::zero_c(); total],
            })
        },
        |s, inv| seed(if inv { &mut s.mid } else { &mut s.src }, R::sample_complex),
        |s| s.exec.c2c(shape, false, &s.src, &mut s.mid),
        |s| check_c2c_1d_mode(len, &s.mid),
        |s| s.exec.c2c(shape, true, &s.mid, &mut s.dst),
        |s| R::check_complex_fn("c2c_1d", &s.dst, total, R::sample_complex, len),
    )
}

pub(super) fn eval_r2c_1d<R: BenchScalar + TensorScalar>(
    len: usize,
    batch: usize,
    use_fftw: bool,
    c2r_primary: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    Complex<R>: TensorScalar,
{
    let shape = [len, batch];
    let half = len / 2 + 1;
    let total = len.checked_mul(batch).ok_or("size overflow")?;
    let spectra = half.checked_mul(batch).ok_or("size overflow")?;
    let build = |window: Option<&mut PeakWindow>| {
        let mut exec = Executor::new(use_fftw, window)?;
        if len == 1 {
            let mut real = [R::zero_r(); 4];
            let mut complex = [R::zero_c(); 3];
            exec.rfft([4, 1], &real, &mut complex)?;
            exec.irfft([4, 1], &complex, &mut real)?;
        }
        Ok(Batch {
            exec,
            src: if c2r_primary {
                Vec::new()
            } else {
                vec![R::zero_r(); total]
            },
            mid: vec![R::zero_c(); spectra],
            dst: vec![R::zero_r(); total],
        })
    };
    let seed_inputs = |s: &mut Batch<R, Complex<R>>, inv| {
        if c2r_primary || inv {
            fill_analytic_c2r_1d_spec(&mut s.mid, len, batch);
        }
        if !c2r_primary {
            seed(&mut s.src, R::sample_real);
        } else if inv {
            seed(&mut s.dst, R::sample_real);
        }
    };
    let irfft = |s: &mut Batch<R, Complex<R>>| s.exec.irfft(shape, &s.mid, &mut s.dst);
    if c2r_primary {
        measure(
            mode,
            build,
            seed_inputs,
            irfft,
            |s| {
                R::check_real_fn(
                    "c2r_1d_fwd_oracle",
                    &s.dst,
                    total,
                    |i| analytic_c2r_1d_inverse_real(len, i / len, i % len),
                    len,
                )
            },
            |s| s.exec.rfft(shape, &s.dst, &mut s.mid),
            |s| {
                R::check_complex_fn(
                    "c2r_1d_roundtrip",
                    &s.mid,
                    spectra,
                    |i| analytic_c2r_1d_spec(len, i / half, i % half),
                    len,
                )
            },
        )
    } else {
        measure(
            mode,
            build,
            seed_inputs,
            |s| s.exec.rfft(shape, &s.src, &mut s.mid),
            |s| check_r2c_1d_mode(len, &s.mid),
            irfft,
            |s| R::check_real_fn("r2c_1d", &s.dst, total, R::sample_real, len),
        )
    }
}

pub(super) fn eval_r2r_1d<R: BenchScalar + FftReal + TensorScalar>(
    len: usize,
    batch: usize,
    kind: R2rKind,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String> {
    real_pair::<R>([len, batch], Some(kind), use_fftw, mode)
}

pub(super) fn eval_dht_1d<R: BenchScalar + FftReal + TensorScalar>(
    len: usize,
    batch: usize,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String> {
    real_pair::<R>([len, batch], None, use_fftw, mode)
}

fn real_pair<R: BenchScalar + FftReal + TensorScalar>(
    shape: [usize; 2],
    kind: Option<R2rKind>,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String> {
    let [len, batch] = shape;
    let total = len.checked_mul(batch).ok_or("size overflow")?;
    let inverse = kind.map(|k| k.inverse_kind());
    let (label, scale) = if kind.is_some() {
        ("r2r_1d", len.saturating_mul(2))
    } else {
        ("dht_1d", len)
    };
    measure(
        mode,
        |window| {
            let mut exec = Executor::new(use_fftw, window)?;
            if use_fftw && len == 1 && kind.is_some() {
                let mut line = [R::zero_r(); 2];
                let mut mid = line;
                exec.real([2, 1], kind, R2rNorm::None, &line, &mut mid)?;
                exec.real([2, 1], inverse, R2rNorm::Inverse, &mid, &mut line)?;
            }
            Ok(Batch {
                exec,
                src: vec![R::zero_r(); total],
                mid: vec![R::zero_r(); total],
                dst: vec![R::zero_r(); total],
            })
        },
        |s, inv| seed(if inv { &mut s.mid } else { &mut s.src }, R::sample_real),
        |s| s.exec.real(shape, kind, R2rNorm::None, &s.src, &mut s.mid),
        |s| match kind {
            Some(kind) => check_r2r_1d_mode(len, kind, &s.mid),
            None => check_dht_1d_mode(len, &s.mid),
        },
        |s| {
            s.exec
                .real(shape, inverse, R2rNorm::Inverse, &s.mid, &mut s.dst)
        },
        |s| R::check_real_fn(label, &s.dst, total, R::sample_real, scale),
    )
}
