//! Process-wide logging for ds41-serve. Installed before argument parsing, threads
//! and dlopen so native diagnostics and the Rust panic hook follow the same policy.
use std::fs::File;
use std::io::{self, Write};
use std::sync::{Arc, Weak};
use std::time::Duration;

#[derive(Debug, PartialEq, Eq)]
enum Mode {
    Inherit,
    Off,
    Usage,
    On,
    Debug,
}

fn parse(value: Option<&str>) -> Result<Mode, ()> {
    match value {
        None => Ok(Mode::Inherit),
        Some("off") => Ok(Mode::Off),
        Some("usage") => Ok(Mode::Usage),
        Some("on") => Ok(Mode::On),
        Some("debug") => Ok(Mode::Debug),
        _ => Err(()),
    }
}

// These bypass stdout and stderr. On preserves legacy diagnostic overrides.
const FILE_TRACES: &[&str] = &[
    "DS41_TRACE_DUMP_PATH",
    "DS41_SPEC_TRACE",
    "DS41_SPEC_TRACE_ROOT",
    "DS41_PREFILL_WAVE_TRACE",
];

pub fn install() -> Result<Option<File>, ()> {
    let value = std::env::var_os("DS41_LOG_MODE");
    let mode = parse(value.as_ref().map(|v| v.to_str().ok_or(())).transpose()?)?;
    if mode == Mode::Inherit {
        return Ok(None);
    }
    // Only explicit modes add usage records. The ordinary diagnostic switches
    // remain independent in on mode. Only standalone debug turns on phase timing.
    EXPLICIT.store(true, std::sync::atomic::Ordering::Relaxed);
    if mode != Mode::On {
        for key in FILE_TRACES {
            std::env::remove_var(key);
        }
    }
    if mode == Mode::Debug {
        std::env::set_var("DS41_PHASE_STATS", "1");
    }
    if matches!(mode, Mode::On | Mode::Debug) {
        return usage_fd().map(Some).map_err(|_| ());
    }
    std::env::remove_var("DS41_PHASE_STATS");
    OFF.store(mode == Mode::Off, std::sync::atomic::Ordering::Relaxed);
    quiet(mode == Mode::Usage).map_err(|_| ())
}

#[cfg(unix)]
fn usage_fd() -> io::Result<File> {
    use std::os::fd::AsFd;
    Ok(File::from(io::stderr().as_fd().try_clone_to_owned()?))
}

#[cfg(not(unix))]
fn usage_fd() -> io::Result<File> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(unix)]
fn quiet(usage: bool) -> io::Result<Option<File>> {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn dup2(old: i32, new: i32) -> i32;
    }
    let sink = File::options().write(true).open("/dev/null")?;
    let output = if usage { Some(usage_fd()?) } else { None };
    for fd in [1, 2] {
        // SAFETY: sink stays open throughout the call. Only the standard process
        // output descriptors are replaced and no other thread exists yet.
        if unsafe { dup2(sink.as_raw_fd(), fd) } < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(output)
}

#[cfg(not(unix))]
fn quiet(_: bool) -> io::Result<Option<File>> {
    Err(io::ErrorKind::Unsupported.into())
}

// Only unsigned counters cross this boundary. A full or closed log sink must
// neither hold a driver lock nor panic on the path that serves requests.
fn emit(out: &mut impl Write, prompt: u64, emitted: u64, reused: u64) -> io::Result<()> {
    // Format first so a short usage record can be a single pipe write even
    // when the normal diagnostic stream is also active.
    let line = format!("{{\"prompt_tokens_total\":{prompt},\"emitted_tokens_total\":{emitted},\"prefix_reused_tokens_total\":{reused}}}\n");
    out.write_all(line.as_bytes())
}

pub fn start(out: Option<File>, driver: &Arc<super::EngineDriver>) -> io::Result<()> {
    let Some(mut out) = out else { return Ok(()) };
    let start = STATS.started.get_or_init(std::time::Instant::now);
    let driver = Arc::downgrade(driver);
    std::thread::Builder::new()
        .name("usage-counters".into())
        .spawn(move || loop {
            std::thread::sleep(Duration::from_secs(60));
            let Some(d) = Weak::upgrade(&driver) else {
                break;
            };
            let prompt = d.frontend_metrics.snapshot().prompt_tokens_total;
            let emitted = d.metrics().emitted_tokens_total;
            let reused = d
                .cached_prefix_stats
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map_or(0, |p| p.reused_tokens_total);
            drop(d);
            let result = emit(&mut out, prompt, emitted, reused);
            STATS.record(result, start.elapsed().as_secs());
        })?;
    Ok(())
}

// Fixed, unlabelled counters distinguish a failed output from a stalled one.
// None of these reads take the writer's locks or touch the output descriptor.
#[derive(Default)]
struct OutputStats {
    started: std::sync::OnceLock<std::time::Instant>,
    written: std::sync::atomic::AtomicU64,
    errors: std::sync::atomic::AtomicU64,
    last_ok: std::sync::atomic::AtomicU64,
}

static STATS: OutputStats = OutputStats {
    started: std::sync::OnceLock::new(),
    written: std::sync::atomic::AtomicU64::new(0),
    errors: std::sync::atomic::AtomicU64::new(0),
    last_ok: std::sync::atomic::AtomicU64::new(0),
};

impl OutputStats {
    fn record(&self, result: io::Result<()>, elapsed: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        if result.is_ok() {
            self.written.fetch_add(1, Relaxed);
            self.last_ok.store(elapsed, Relaxed);
        } else {
            self.errors.fetch_add(1, Relaxed);
        }
    }

    fn render(&self, elapsed: u64) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        format!(
            "# HELP ds41_usage_log_enabled Whether the periodic usage writer is enabled.\n\
             # TYPE ds41_usage_log_enabled gauge\nds41_usage_log_enabled {}\n\
             # HELP ds41_usage_log_writes_total Completed usage records written to the output descriptor.\n\
             # TYPE ds41_usage_log_writes_total counter\nds41_usage_log_writes_total {}\n\
             # HELP ds41_usage_log_errors_total Failed writes of aggregate usage records.\n\
             # TYPE ds41_usage_log_errors_total counter\nds41_usage_log_errors_total {}\n\
             # HELP ds41_usage_log_age_seconds Seconds since last successful write or writer startup, zero when disabled.\n\
             # TYPE ds41_usage_log_age_seconds gauge\nds41_usage_log_age_seconds {}\n",
            u8::from(self.started.get().is_some()),
            self.written.load(Relaxed),
            self.errors.load(Relaxed),
            elapsed.saturating_sub(self.last_ok.load(Relaxed))
        )
    }
}

fn prometheus() -> String {
    let elapsed = STATS.started.get().map_or(0, |t| t.elapsed().as_secs());
    STATS.render(elapsed)
}

// Explicit modes publish only a fixed schema. Reconstruct the metadata from
// constants. Never relay arbitrary labels, comments, timestamps or exemplars.
static OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn off() -> bool {
    OFF.load(std::sync::atomic::Ordering::Relaxed)
}

static EXPLICIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn scalar(name: &str) -> Option<&'static str> {
    match name {
        "ds41_steps_total"
        | "ds41_draft_tokens_total"
        | "ds41_accepted_tokens_total"
        | "ds41_emitted_tokens_total"
        | "ds41_prompt_tokens_total"
        | "ds41_spec_slot_steps_total"
        | "ds41_sam_accepted_total"
        | "ds41_prefix_cache_hits"
        | "ds41_prefix_cache_misses"
        | "ds41_prefix_reused_tokens_total"
        | "ds41_prefix_prefilled_tokens_total"
        | "ds41_prefix_shared_adoptions_total"
        | "ds41_numerical_faults_total"
        | "ds41_vision_late_decodes_total"
        | "ds41_vision_cache_evictions_total"
        | "ds41_usage_log_writes_total"
        | "ds41_usage_log_errors_total" => Some("counter"),
        "ds41_active_slots"
        | "ds41_slots_total"
        | "ds41_queue_depth"
        | "ds41_kv_used_tokens"
        | "ds41_kv_pool_tokens"
        | "ds41_avg_accepted_drafts_per_step"
        | "ds41_avg_emitted_tokens_per_step"
        | "ds41_vision_cache_bytes"
        | "ds41_vision_cache_images"
        | "ds41_usage_log_enabled"
        | "ds41_usage_log_age_seconds" => Some("gauge"),
        _ => None,
    }
}

fn allowed_sample(key: &str) -> bool {
    if scalar(key).is_some() {
        return true;
    }
    if matches!(
        key,
        "ds41_requests_completed_total{outcome=\"ok\"}"
            | "ds41_requests_completed_total{outcome=\"cancelled\"}"
            | "ds41_requests_completed_total{outcome=\"error\"}"
            | "ds41_vision_images_total{result=\"cached\"}"
            | "ds41_vision_images_total{result=\"skipped\"}"
            | "ds41_vision_images_total{result=\"encoded\"}"
    ) {
        return true;
    }
    for family in [
        "ds41_time_to_first_token_seconds",
        "ds41_request_duration_seconds",
    ] {
        if let Some(suffix) = key.strip_prefix(family) {
            if matches!(suffix, "_sum" | "_count" | "_bucket{le=\"+Inf\"}") {
                return true;
            }
            if let Some(bound) = suffix
                .strip_prefix("_bucket{le=\"")
                .and_then(|s| s.strip_suffix("\"}"))
            {
                return super::LATENCY_BUCKET_BOUNDS_SECS
                    .iter()
                    .any(|x| x.to_string() == bound);
            }
        }
    }
    false
}

fn aggregate_only(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    for line in body.lines() {
        if let Some(meta) = line.strip_prefix("# TYPE ") {
            let Some((name, kind)) = meta.split_once(' ') else {
                continue;
            };
            let expected = match name {
                "ds41_requests_completed_total" | "ds41_vision_images_total" => Some("counter"),
                "ds41_time_to_first_token_seconds" | "ds41_request_duration_seconds" => {
                    Some("histogram")
                }
                _ => scalar(name),
            };
            if expected != Some(kind) {
                continue;
            }
        } else {
            let Some((key, value)) = line.split_once(' ') else {
                continue;
            };
            if !allowed_sample(key)
                || !value
                    .parse::<f64>()
                    .is_ok_and(|n| n.is_finite() && n >= 0.0)
            {
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

pub fn exposition(mut body: String) -> String {
    if EXPLICIT.load(std::sync::atomic::Ordering::Relaxed) {
        body.push_str(&prometheus());
        aggregate_only(&body)
    } else {
        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_metrics_exclude_untrusted_values() {
        let good = concat!(
            "# TYPE ds41_prompt_tokens_total counter\n",
            "ds41_prompt_tokens_total 42\n",
            "ds41_time_to_first_token_seconds_bucket{le=\"5\"} 7\n",
            "ds41_request_duration_seconds_bucket{le=\"+Inf\"} 9\n",
            "ds41_requests_completed_total{outcome=\"ok\"} 6\n",
            "ds41_vision_images_total{result=\"cached\"} 3\n",
        );
        let bad = concat!(
            "# HELP ds41_prompt_tokens_total marker\n",
            "# TYPE ds41_prompt_tokens_total marker\n",
            "ds41_prompt_tokens_total{user=\"marker\"} 99\n",
            "ds41_prompt_tokens_total 99 # marker\n",
            "ds41_prompt_tokens_total 99 1729000100\n",
            "ds41_prompt_tokens_total NaN\n",
            "ds41_time_to_first_token_seconds_bucket{le=\"501\"} 4\n",
            "ds41_requests_completed_total{outcome=\"marker\"} 2\n",
            "ds41_vision_images_total{result=\"cached\",text=\"marker\"} 1\n",
            "ds41_unknown_total 4\n",
        );
        assert_eq!(aggregate_only(&format!("{bad}{good}")), good);
    }

    #[test]
    fn writer_health_is_numeric_and_reset_safe() {
        let status = OutputStats::default();
        assert!(status.render(0).contains("\nds41_usage_log_enabled 0\n"));
        status.started.get_or_init(std::time::Instant::now);
        status.record(Ok(()), 60);
        status.record(Err(io::ErrorKind::BrokenPipe.into()), 120);
        let result = status.render(131);
        for sample in [
            "enabled 1",
            "writes_total 1",
            "errors_total 1",
            "age_seconds 71",
        ] {
            assert!(aggregate_only(&result).contains(&format!("\nds41_usage_log_{sample}\n")));
        }
    }

    #[test]
    fn exact_modes_only() {
        assert_eq!(parse(None), Ok(Mode::Inherit));
        for (s, mode) in [
            ("off", Mode::Off),
            ("usage", Mode::Usage),
            ("on", Mode::On),
            ("debug", Mode::Debug),
        ] {
            assert_eq!(parse(Some(s)), Ok(mode));
        }
        for v in ["", "ON", "Usage", "debug ", "off\n"] {
            assert!(parse(Some(v)).is_err());
        }
    }

    #[test]
    fn only_three_unsigned_fields() {
        let mut buf = Vec::new();
        emit(&mut buf, 0, 42, u64::MAX).unwrap();
        assert_eq!(buf, b"{\"prompt_tokens_total\":0,\"emitted_tokens_total\":42,\"prefix_reused_tokens_total\":18446744073709551615}\n");
        assert!(emit(&mut &mut [0u8; 1][..], 1, 2, 3).is_err());
    }

    // Isolate process-wide redirection in subprocesses, never the test runner.
    #[cfg(unix)]
    #[test]
    fn process_modes() {
        const CHILD: &str = "DS41_MODE_TEST_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let target = install().unwrap_or_else(|_| std::process::exit(2));
            let chosen = std::env::var("DS41_LOG_MODE").ok();
            let expected = match chosen.as_deref() {
                None | Some("on") => Some("fixture"),
                Some("debug") => Some("1"),
                _ => None,
            };
            if std::env::var("DS41_PHASE_STATS").ok().as_deref() != expected {
                std::process::exit(4);
            }
            for key in FILE_TRACES {
                if std::env::var_os(key).is_some() != matches!(chosen.as_deref(), None | Some("on"))
                {
                    std::process::exit(3);
                }
            }
            if off() != (chosen.as_deref() == Some("off"))
                || EXPLICIT.load(std::sync::atomic::Ordering::Relaxed) != chosen.is_some()
            {
                std::process::exit(5);
            }
            if target.is_some() != matches!(chosen.as_deref(), Some("usage" | "on" | "debug")) {
                std::process::exit(6);
            }
            println!("stdout-fixture");
            eprintln!("stderr-fixture");
            if let Some(mut out) = target {
                emit(&mut out, 1, 2, 3).unwrap();
            }
            std::process::exit(0);
        }
        for mode in ["unset", "off", "usage", "on", "debug", "invalid"] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "log_mode::tests::process_modes", "--nocapture"])
                .env(CHILD, "1")
                .env("DS41_PHASE_STATS", "fixture")
                .env_remove("DS41_LOG_MODE");
            if mode != "unset" {
                cmd.env("DS41_LOG_MODE", mode);
            }
            for key in FILE_TRACES {
                cmd.env(key, "fixture");
            }
            let result = cmd.output().unwrap();
            assert_eq!(
                result.status.code(),
                Some(if mode == "invalid" { 2 } else { 0 })
            );
            let visible = matches!(mode, "unset" | "on" | "debug");
            assert_eq!(
                String::from_utf8_lossy(&result.stdout).contains("stdout-fixture"),
                visible
            );
            match mode {
                "unset" | "on" | "debug" => {
                    let msg = String::from_utf8_lossy(&result.stderr);
                    assert!(msg.contains("stderr-fixture"));
                    assert_eq!(msg.contains("prompt_tokens_total"), mode != "unset");
                }
                "usage" => {
                    let mut expected = Vec::new();
                    emit(&mut expected, 1, 2, 3).unwrap();
                    assert_eq!(result.stderr, expected);
                }
                _ => assert!(result.stderr.is_empty()),
            }
        }
    }
}
