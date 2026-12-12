use std::ffi::CStr;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

fn resolved_global_symbol_addr(symbol: &CStr) -> Option<usize> {
    let ptr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr()) };
    (!ptr.is_null()).then_some(ptr as usize)
}

fn resolved_resident_lib_symbol_addr(sonames: &[&CStr], symbol: &CStr) -> Option<usize> {
    for soname in sonames {
        let handle = unsafe { libc::dlopen(soname.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD) };
        if handle.is_null() {
            continue;
        }
        let ptr = unsafe { libc::dlsym(handle, symbol.as_ptr()) };
        unsafe {
            libc::dlclose(handle);
        }
        if !ptr.is_null() {
            return Some(ptr as usize);
        }
    }
    None
}

#[cfg(target_os = "linux")]
pub(crate) fn parse_proc_maps_entry(line: &str, addr: usize) -> Option<(u64, u64, &str)> {
    let mut parts = line.split_whitespace();
    let range = parts.next()?;
    let _perms = parts.next()?;
    let _offset = parts.next()?;
    let dev_field = parts.next()?;
    let ino_field = parts.next()?;
    let (start_hex, end_hex) = range.split_once('-')?;
    let start = usize::from_str_radix(start_hex, 16).ok()?;
    let end = usize::from_str_radix(end_hex, 16).ok()?;
    if addr < start || addr >= end {
        return None;
    }
    let (maj_hex, min_hex) = dev_field.split_once(':')?;
    let maj = u32::from_str_radix(maj_hex, 16).ok()?;
    let min = u32::from_str_radix(min_hex, 16).ok()?;
    let ino = ino_field.parse::<u64>().ok()?;
    if ino == 0 {
        return None;
    }
    let pos = line.find('/')?;
    let path_str = line[pos..].trim();
    if path_str.ends_with(" (deleted)") {
        return None;
    }
    Some((libc::makedev(maj, min), ino, path_str))
}

#[cfg(target_os = "linux")]
fn sha256_for_addr(addr: usize) -> Option<String> {
    use std::os::unix::fs::MetadataExt;

    let maps = fs::read_to_string("/proc/self/maps").ok()?;
    for line in maps.lines() {
        let Some((want_dev, want_ino, path_str)) = parse_proc_maps_entry(line, addr) else {
            continue;
        };
        let mut file = File::open(Path::new(path_str)).ok()?;
        let meta = file.metadata().ok()?;
        if meta.dev() != want_dev || meta.ino() != want_ino {
            return None;
        }
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).ok()?;
        return Some(crate::sha256_bytes(&bytes));
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn sha256_for_addr(addr: usize) -> Option<String> {
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::dladdr(addr as *const libc::c_void, &mut info) };
    if rc == 0 || info.dli_fname.is_null() {
        return None;
    }
    let cstr = unsafe { CStr::from_ptr(info.dli_fname) };
    let bytes = fs::read(Path::new(cstr.to_str().ok()?)).ok()?;
    Some(crate::sha256_bytes(&bytes))
}

pub fn sha256_of_global_symbol(symbol: &CStr) -> Option<String> {
    sha256_for_addr(resolved_global_symbol_addr(symbol)?)
}

const FFTW_SYMBOLS: [(&[&CStr], &CStr); 2] = [
    (
        &[c"libfftw3.so.3", c"libfftw3.3.dylib", c"libfftw3.dylib"],
        c"fftw_version",
    ),
    (
        &[c"libfftw3f.so.3", c"libfftw3f.3.dylib", c"libfftw3f.dylib"],
        c"fftwf_version",
    ),
];

/// Runtime version and owner digest for f64 and f32, in that order.
pub fn fftw_identities() -> [(String, String); 2] {
    #[cfg(not(measured_e2))]
    let versions = [
        pencil_fftw::runtime_version::<f64>().ok(),
        pencil_fftw::runtime_version::<f32>().ok(),
    ];
    #[cfg(measured_e2)]
    let provider = pencil_fft::Fftw::load(
        pencil_fft::FftwPlanning::Estimate,
        std::num::NonZeroUsize::MIN,
    )
    .ok();

    std::array::from_fn(|i| {
        #[cfg(not(measured_e2))]
        let available = versions[i].is_some();
        #[cfg(measured_e2)]
        let available = provider.is_some();
        if !available {
            return ("unavailable".into(), "unavailable".into());
        }
        let (sonames, symbol) = FFTW_SYMBOLS[i];
        let addr = resolved_resident_lib_symbol_addr(sonames, symbol);
        #[cfg(not(measured_e2))]
        let version = versions[i].clone();
        #[cfg(measured_e2)]
        let version = addr.map(|ptr| {
            // SAFETY: both FFTW version symbols are NUL-terminated char arrays.
            // The loaded provider keeps both libraries resident during the copy.
            unsafe { CStr::from_ptr(ptr as *const libc::c_char) }
                .to_string_lossy()
                .into_owned()
        });
        (
            version.unwrap_or_else(|| "unknown".into()),
            addr.and_then(sha256_for_addr)
                .unwrap_or_else(|| "unknown".into()),
        )
    })
}
