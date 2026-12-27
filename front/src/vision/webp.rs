//! Still WebP. Check the container and the dimensions before allocating pixels.

use super::{check_file_size, rgb_len, DECODE_MEM_BUDGET};
use std::io::{self, Read, Write};
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::os::raw::c_int;
use std::os::unix::net::UnixStream;
use std::process::{Command, Stdio};

const BAD_HEADER: &str = "invalid or truncated WebP header";
const ANIMATED: &str = "animated WebP is not supported. Send a still image";
const MISSING: &str = "WebP decoder unavailable. Install the libwebp7 package (libwebp.so.7)";
const BAD_DATA: &str = "failed to decode WebP pixel data (corrupt file or decoder memory limit)";
const NO_WORKER: &str = "cannot start the WebP decoder with a memory limit";

extern "C" {
    fn ds41_webp_available() -> c_int;
    fn ds41_webp_check(data: *const u8, len: usize, w: c_int, h: c_int) -> c_int;
    fn ds41_webp_limit(budget: usize) -> c_int;
    fn ds41_webp_rgb(data: *const u8, len: usize, dst: *mut u8, bytes: usize, stride: c_int) -> c_int;
}

// libwebp can read a header even when the file ends early. Check all chunk
// lengths, including the pad byte, and compare the canvas with the frame.
fn header(raw: &[u8]) -> Result<(u32, u32), String> {
    let le32 = |p: &[u8]| u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
    if raw.get(8..12) != Some(b"WEBP") || !raw.starts_with(b"RIFF") || le32(&raw[4..]) as usize != raw.len() - 8 {
        return Err(BAD_HEADER.into());
    }
    let mut chunks = &raw[12..];
    let mut canvas = None;
    let mut frame = None;
    let mut alpha_flag = false;
    let mut alpha = false;
    while !chunks.is_empty() {
        let head = chunks.get(..8).ok_or(BAD_HEADER)?;
        let n = le32(&head[4..]) as usize;
        let data = chunks[8..].get(..n).ok_or(BAD_HEADER)?;
        let first = chunks.len() == raw.len() - 12;
        chunks = &chunks[8 + n..];
        if n % 2 != 0 {
            chunks = chunks.strip_prefix(&[0]).ok_or(BAD_HEADER)?;
        }
        match &head[..4] {
            b"ANIM" | b"ANMF" => return Err(ANIMATED.into()),
            b"VP8X" if first && n == 10 => {
                if data[0] & 2 != 0 {
                    return Err(ANIMATED.into());
                }
                alpha_flag = data[0] & 0x10 != 0;
                let side = |p: &[u8]| 1 + u32::from_le_bytes([p[0], p[1], p[2], 0]);
                let (w, h) = (side(&data[4..]), side(&data[7..]));
                rgb_len(w, h)?;
                canvas = Some((w, h));
            }
            b"ALPH" if alpha_flag && frame.is_none() && !alpha && n > 1 => alpha = true,
            b"VP8 " if frame.is_none() && n >= 10 && data[0] & 1 == 0 && data[3..6] == [0x9d, 1, 0x2a] => {
                if alpha_flag && !alpha {
                    return Err(BAD_HEADER.into());
                }
                let side = |p: &[u8]| u32::from(u16::from_le_bytes([p[0], p[1]]) & 0x3fff);
                frame = Some((side(&data[6..]), side(&data[8..])));
            }
            b"VP8L" if frame.is_none() && !alpha && n >= 5 && data[0] == 0x2f && data[4] >> 5 == 0 => {
                let bits = le32(&data[1..]);
                frame = Some((1 + (bits & 0x3fff), 1 + ((bits >> 14) & 0x3fff)));
            }
            b"VP8X" | b"VP8 " | b"VP8L" | b"ALPH" => return Err(BAD_HEADER.into()),
            _ if first => return Err(BAD_HEADER.into()),
            _ => {} // metadata
        }
    }
    let size = frame.ok_or(BAD_HEADER)?;
    if canvas.is_some_and(|c| c != size) {
        return Err("WebP canvas and frame dimensions disagree".into());
    }
    Ok(size)
}

fn buffer(bytes: usize) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(bytes).map_err(|_| io::ErrorKind::OutOfMemory)?;
    buf.resize(bytes, 0);
    Ok(buf)
}

fn run_worker() -> io::Result<()> {
    let mut pipe = std::fs::File::from(io::stdin().as_fd().try_clone_to_owned()?);
    let mut size = [0; 4];
    pipe.read_exact(&mut size)?;
    let len = u32::from_le_bytes(size) as usize;
    check_file_size(len).map_err(|_| io::ErrorKind::InvalidData)?;
    let mut raw = buffer(len)?;
    pipe.read_exact(&mut raw)?;
    let (w, h) = header(&raw).map_err(|_| io::ErrorKind::InvalidData)?;
    let bytes = rgb_len(w, h).map_err(|_| io::ErrorKind::InvalidData)?;
    match unsafe { ds41_webp_check(raw.as_ptr(), len, w as c_int, h as c_int) } {
        1 => {}
        -1 => return pipe.write_all(&[0]), // missing or incompatible library
        _ => return Err(io::ErrorKind::InvalidData.into()),
    }
    let mut rgb = buffer(bytes)?;
    if unsafe { ds41_webp_rgb(raw.as_ptr(), len, rgb.as_mut_ptr(), bytes, (w * 3) as c_int) } == 0 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    pipe.write_all(&[1])?;
    pipe.write_all(&rgb)
}

// The lossless decoder can allocate large Huffman tables even for a small
// image. Limit the whole decoder process. Never set a limit on the server.
pub(crate) fn worker() -> ! {
    // Only the local tests may run without an address space limit.
    if unsafe { ds41_webp_limit(DECODE_MEM_BUDGET) } == 0 && !cfg!(all(test, target_os = "macos")) {
        std::process::exit(2);
    }
    #[cfg(all(test, target_os = "linux"))]
    assert!(Vec::<u8>::new().try_reserve_exact(DECODE_MEM_BUDGET).is_err());
    std::process::exit(i32::from(run_worker().is_err()))
}

// One private socket carries the file out and exactly one RGB buffer back.
// The caller holds a decode permit until after the child has been reaped.
fn pixels(raw: &[u8], bytes: usize, cancelled: &dyn Fn() -> bool) -> io::Result<Vec<u8>> {
    let (mut pipe, other) = UnixStream::pair()?;
    let timeout = Some(crate::READ_TIMEOUT);
    pipe.set_read_timeout(timeout)?;
    pipe.set_write_timeout(timeout)?;
    #[cfg(target_os = "linux")]
    let mut cmd = Command::new("/proc/self/exe");
    #[cfg(not(target_os = "linux"))]
    let mut cmd = Command::new(std::env::current_exe()?);
    #[cfg(not(test))]
    cmd.arg("--decode-webp");
    #[cfg(test)]
    cmd.args(["--exact", "vision::webp::worker_entry"]).env("WEBP_TEST_WORKER", "1");
    let mut child = cmd.stdin(OwnedFd::from(other)).stdout(Stdio::null()).spawn()?;
    drop(cmd);
    let reply: io::Result<_> = (|| {
        pipe.write_all(&(raw.len() as u32).to_le_bytes())?;
        pipe.write_all(raw)?;
        // Wait for the worker's answer before allocating a second RGB buffer.
        let start = std::time::Instant::now();
        loop {
            if cancelled() {
                return Err(io::ErrorKind::Interrupted.into());
            }
            if crate::posix_shutdown::poll_readable(pipe.as_raw_fd(), 50) {
                break;
            }
            if start.elapsed() >= crate::READ_TIMEOUT {
                return Err(io::ErrorKind::TimedOut.into());
            }
        }
        let mut ok = [0];
        pipe.read_exact(&mut ok)?;
        if ok != [1] {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let mut rgb = buffer(bytes)?;
        pipe.read_exact(&mut rgb)?;
        Ok(rgb)
    })();
    if reply.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    if status.code() == Some(2) {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    let rgb = reply?;
    if !status.success() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(rgb)
}

pub(super) fn decode(raw: &[u8], cancelled: &dyn Fn() -> bool) -> Result<(u32, u32, Vec<u8>), String> {
    let stop = || crate::SHUTDOWN_REQUESTED.load(std::sync::atomic::Ordering::Acquire) || cancelled();
    if stop() {
        return Err("client disconnected".into());
    }
    let (w, h) = header(raw)?;
    let bytes = rgb_len(w, h)?;
    if unsafe { ds41_webp_available() } == 0 {
        return Err(MISSING.into());
    }
    let rgb = pixels(raw, bytes, &stop).map_err(|e| match e.kind() {
        io::ErrorKind::Interrupted => "client disconnected",
        io::ErrorKind::Unsupported => MISSING,
        io::ErrorKind::PermissionDenied | io::ErrorKind::NotFound => NO_WORKER,
        _ => BAD_DATA,
    })?;
    Ok((w, h, rgb))
}

#[test]
fn worker_entry() {
    if std::env::var_os("WEBP_TEST_WORKER").is_some() {
        worker();
    }
    // Cancel after the child has been started, without waiting for a decode.
    let result = pixels(tests::LOSSLESS, 12, &|| true);
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Interrupted);
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::vision::{self, MAX_RAW_IMAGE_BYTES};

    fn decode_image_rgb(raw: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
        vision::decode_image_rgb(raw, &|| false)
    }

    // Four colors, 2 by 2. Alpha is 0, 79, 128 and 255. The animation has two frames.
    const LOSSY: &[u8] = &[
        82, 73, 70, 70, 60, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 32, 48, 0, 0, 0, 144, 1,
        0, 157, 1, 42, 2, 0, 2, 0, 1, 64, 32, 37, 156, 0, 2, 231, 89, 183, 184, 0, 254, 232,
        175, 187, 125, 1, 251, 204, 253, 47, 242, 14, 9, 218, 174, 96, 170, 32, 162, 1, 110, 41, 65, 0,
        0, 0,
    ];
    pub(crate) const LOSSLESS: &[u8] = &[
        82, 73, 70, 70, 60, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76, 47, 0, 0, 0, 47, 1,
        64, 0, 0, 31, 32, 16, 32, 94, 84, 88, 147, 225, 94, 72, 64, 108, 144, 92, 182, 207, 34, 161,
        0, 26, 179, 72, 36, 149, 52, 154, 255, 0, 235, 26, 23, 144, 13, 80, 166, 10, 155, 136, 254, 199,
        14, 0,
    ];
    const ALPHA: &[u8] = &[
        82, 73, 70, 70, 66, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76, 53, 0, 0, 0, 47, 1,
        64, 0, 16, 31, 32, 16, 32, 94, 84, 88, 147, 225, 94, 72, 64, 108, 144, 92, 182, 207, 34, 161,
        0, 26, 179, 72, 36, 149, 52, 18, 8, 16, 14, 53, 57, 146, 24, 32, 186, 205, 87, 32, 27, 160,
        76, 21, 54, 17, 253, 143, 29, 0,
    ];
    const EXTENDED: &[u8] = &[
        82, 73, 70, 70, 110, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 88, 10, 0, 0, 0, 16, 0,
        0, 0, 1, 0, 0, 1, 0, 0, 65, 76, 80, 72, 5, 0, 0, 0, 0, 0, 79, 128, 255, 0,
        86, 80, 56, 32, 66, 0, 0, 0, 240, 1, 0, 157, 1, 42, 2, 0, 2, 0, 0, 192, 18, 37,
        136, 2, 116, 186, 0, 3, 8, 241, 191, 128, 0, 254, 245, 99, 255, 127, 254, 83, 63, 246, 142, 223,
        229, 95, 255, 213, 161, 201, 217, 208, 20, 240, 100, 163, 104, 126, 255, 229, 43, 249, 243, 242, 15, 143,
        191, 213, 216, 159, 9, 242, 192, 0,
    ];
    pub(crate) const ANIMATION: &[u8] = &[
        82, 73, 70, 70, 140, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 88, 10, 0, 0, 0, 2, 0,
        0, 0, 1, 0, 0, 1, 0, 0, 65, 78, 73, 77, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        65, 78, 77, 70, 46, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 110, 0,
        0, 2, 86, 80, 56, 76, 21, 0, 0, 0, 47, 1, 64, 0, 0, 7, 80, 218, 154, 19, 72, 218,
        226, 109, 127, 255, 227, 136, 136, 254, 7, 0, 65, 78, 77, 70, 42, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 1, 0, 0, 110, 0, 0, 0, 86, 80, 56, 76, 17, 0, 0, 0, 47, 1,
        64, 0, 0, 7, 208, 155, 54, 52, 175, 255, 129, 136, 232, 127, 0, 0,
    ];
    pub(crate) const PNG: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0,
        0, 2, 8, 6, 0, 0, 0, 114, 182, 13, 36, 0, 0, 0, 26, 73, 68, 65, 84, 120, 156, 99,
        20, 84, 50, 102, 16, 183, 200, 245, 103, 104, 74, 225, 106, 248, 117, 121, 219, 127, 0, 36, 70, 6,
        101, 73, 95, 210, 16, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];

    pub(crate) fn available() -> bool {
        if unsafe { ds41_webp_available() } == 0 {
            eprintln!("SKIP WebP decode: {MISSING}");
            return false;
        }
        true
    }

    #[test]
    fn labels_and_inline_urls() {
        for mt in ["image/png", "image/jpeg", "image/jpg", "image/webp", " IMAGE/WebP "] {
            assert!(vision::is_supported_media_type(mt));
            let url = format!("data:{mt};BASE64,QQ==");
            assert_eq!(vision::parse_data_image_url(&url).unwrap(), b"A");
        }
        for url in ["data:image/webp,QQ==", "file:///test.webp", "https://example.com/a.webp"] {
            assert!(vision::data_url_payload(url).is_err());
        }
        let err = vision::data_url_payload("data:image/gif;base64,QQ==").unwrap_err();
        assert!(err.contains("image/webp") && err.contains("image/gif"));
        assert!(MISSING.contains("libwebp7") && !vision::is_overload(MISSING));
    }

    #[test]
    fn still_headers_and_truncation() {
        for file in [LOSSY, LOSSLESS, ALPHA, EXTENDED] {
            assert_eq!(header(file).unwrap(), (2, 2));
            for end in 0..file.len() {
                assert!(decode_image_rgb(&file[..end]).is_err(), "cut at {end}");
            }
        }
        assert_eq!(decode_image_rgb(ANIMATION).unwrap_err(), ANIMATED);
        let mut hidden = ANIMATION.to_vec();
        hidden[20] = 0;
        assert_eq!(decode_image_rgb(&hidden).unwrap_err(), ANIMATED);
        let mut wrong = EXTENDED.to_vec();
        wrong[24] = 2;
        assert!(decode_image_rgb(&wrong).unwrap_err().contains("dimensions disagree"));
        for i in [0, 8, 12, 16, 30, 34, 43, 55] {
            let mut bad = EXTENDED.to_vec();
            bad[i] ^= 0xff;
            assert!(header(&bad).is_err(), "byte {i}");
        }
    }

    #[test]
    fn limits_before_decode() {
        let mut file = LOSSLESS.to_vec();
        file[21..25].copy_from_slice(&(7999u32 | (3999 << 14)).to_le_bytes());
        assert_eq!(header(&file).unwrap(), (8000, 4000));
        assert_eq!(rgb_len(8000, 4000), Ok(96_000_000));
        file[21..25].copy_from_slice(&(8000u32 | (3999 << 14)).to_le_bytes());
        assert!(decode_image_rgb(&file).unwrap_err().contains("pixel count"));
        let mut file = EXTENDED.to_vec();
        file[25] = 64;
        assert!(decode_image_rgb(&file).unwrap_err().contains("exceeds max 16384"));
        let mut file = LOSSY.to_vec();
        file[26] = 0;
        assert!(decode_image_rgb(&file).unwrap_err().contains("positive"));
        file.resize(MAX_RAW_IMAGE_BYTES + 1, 0);
        assert_eq!(decode_image_rgb(&file).unwrap_err(), "image payload too large");
    }

    #[test]
    fn rgb_matches_converted_pixels() {
        if !available() { return; }
        // Image.open(file).convert("RGB").tobytes(), including the color at alpha zero.
        let exact = [17, 34, 51, 40, 90, 160, 130, 100, 10, 250, 211, 182];
        for (file, rgb) in [
            (LOSSY, [31, 35, 27, 87, 90, 82, 95, 99, 91, 215, 219, 211]),
            (EXTENDED, [48, 28, 0, 100, 80, 48, 115, 96, 64, 234, 214, 182]),
            (LOSSLESS, exact), (ALPHA, exact), (PNG, exact),
        ] {
            assert_eq!(decode_image_rgb(file).unwrap(), (2, 2, rgb.to_vec()));
        }
        assert_eq!(unsafe { ds41_webp_check(LOSSY.as_ptr(), LOSSY.len(), 3, 2) }, 0);
        assert_eq!(unsafe { ds41_webp_check(ANIMATION.as_ptr(), ANIMATION.len(), 2, 2) }, 0);
        // Keep the lengths consistent so the cut reaches the pixel decoder.
        let mut cut = LOSSLESS[..32].to_vec();
        cut[4] = 24;
        cut[16] = 12;
        assert_eq!(decode_image_rgb(&cut).unwrap_err(), BAD_DATA);
    }

    #[test]
    fn cached_and_deferred_pixels() {
        if !available() { return; }
        let cache = vision::FeatureCache::new(4 << 20, 0, false, Box::new(|| Some(8 << 20)));
        cache.activate(b"test");
        let get = || vision::resolve_image(ALPHA.to_vec(), &cache).unwrap();
        let cancelled = vision::Preparing::new(&|| true, 0);
        assert_eq!(vision::resolve_image_until("!", &cache, &cancelled).unwrap_err(), "client disconnected");
        let image = get();
        assert_eq!(image.source_id, cache.source_id(ALPHA));
        assert_ne!(image.source_id, cache.source_id(PNG));
        cache.admit(image.source_id, image.grid(), None);
        let mut late = get();
        assert!(late.patches_f32.is_empty());
        assert_eq!(late.raw._reservation.bytes, ALPHA.len());
        assert_eq!(late.materialize_until(None, &|| true, &mut || false), Err(vision::SubmitResolveError::Disconnected));
        let expired = Some(std::time::Instant::now());
        assert_eq!(late.materialize_until(expired, &|| false, &mut || false), Err(vision::SubmitResolveError::TimedOut));
        late.materialize_until(None, &|| false, &mut || false).unwrap();
        assert_eq!(late.patches_f32, image.patches_f32);
        assert!(late.raw.bytes.is_empty());
        cache.admit(image.source_id, image.grid(), cache.output_buffer(image.span_tokens));
        let hit = get();
        assert!(hit.features.is_some() && hit.raw.bytes.is_empty() && hit.patches_f32.is_empty());
    }
}
