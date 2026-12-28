//! `DS41_WAITLIST`: requests that came while all places were taken wait here instead of being refused.
//!
//! Only the driver thread touches the list. The thread of each request waits for its answer as before and watches its client.
//! Nothing is sent to the client before the engine has taken the request, so a refusal after the wait is still a plain 503 or 529.

use crate::{env_u32, ffi, max_http_connections, SubmitJob, SubmitReply};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The engine never runs more requests at once, however many slots it has (`ds41::kMaxSlots`).
const MAX_RUNNING: u32 = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// 0 = no list.
    pub requests: usize,
    pub bytes: usize,
    pub wait: Duration,
    pub running: u32,
    /// Prompt and answer together. A longer request never gets a place.
    pub tokens: usize,
}

impl Limits {
    pub fn from_env(info: &ffi::Ds41EngineInfo) -> Self {
        Self::new(info, env_u32("DS41_WAITLIST", 0), env_u32("DS41_WAITLIST_MIB", 128), env_u32("DS41_WAITLIST_SECS", 45))
    }

    pub fn new(info: &ffi::Ds41EngineInfo, requests: u32, mib: u32, secs: u32) -> Self {
        let longest = |limit: u32| if limit == 0 { usize::MAX } else { limit as usize };
        Self {
            // Each one keeps its connection. The other half is for running requests, /health and /metrics.
            requests: (requests as usize).min(max_http_connections(info.max_slots) / 2),
            bytes: (mib as usize) << 20,
            wait: Duration::from_secs(secs.into()),
            running: info.max_slots.min(MAX_RUNNING),
            tokens: longest(info.kv_pool_tokens).min(longest(info.max_model_len)),
        }
    }
}

/// What the HTTP threads see of the list.
#[derive(Default)]
pub struct Shared {
    /// The server stops: nobody waits any more.
    pub closed: AtomicBool,
    requests: AtomicU64,
    bytes: AtomicU64,
    started: AtomicU64,
    full: AtomicU64,
    expired: AtomicU64,
    left: AtomicU64,
}

impl Shared {
    pub fn prometheus(&self) -> String {
        let n = |v: &AtomicU64| v.load(Ordering::Relaxed);
        format!(
            "# TYPE ds41_waitlist_requests gauge\nds41_waitlist_requests {}\n\
             # TYPE ds41_waitlist_bytes gauge\nds41_waitlist_bytes {}\n\
             # TYPE ds41_waitlist_total counter\n\
             ds41_waitlist_total{{outcome=\"started\"}} {}\n\
             ds41_waitlist_total{{outcome=\"full\"}} {}\n\
             ds41_waitlist_total{{outcome=\"expired\"}} {}\n\
             ds41_waitlist_total{{outcome=\"left\"}} {}\n",
            n(&self.requests), n(&self.bytes), n(&self.started), n(&self.full), n(&self.expired), n(&self.left),
        )
    }
}

pub struct WaitList {
    limits: Limits,
    jobs: VecDeque<SubmitJob>, // by arrival
    bytes: usize,
    shared: Arc<Shared>,
}

impl WaitList {
    pub fn new(limits: Limits, shared: Arc<Shared>) -> Self {
        Self { limits, jobs: VecDeque::new(), bytes: 0, shared }
    }

    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// Whether a running place is free. Internal requests of the engine count, so only the engine knows.
    pub fn place_free(&self, engine: &ffi::LoadedEngine) -> bool {
        engine.metrics().active_slots < self.limits.running
    }

    /// Whether this request can start at all once a place is free. If not, the engine says at once why.
    pub fn may_hold(&self, job: &SubmitJob) -> bool {
        self.limits.requests > 0
            && !self.shared.closed.load(Ordering::Acquire)
            && job.arrived.is_some()
            && job.prompt_ids.len().saturating_add(job.params.max_tokens.max(0) as usize) <= self.limits.tokens
    }

    /// Takes a request in, by arrival: one with a picture comes back here if the engine had to ask for its pixels.
    /// If that is too much, those who came last are refused.
    pub fn push(&mut self, job: SubmitJob) {
        self.bytes += bytes(&job);
        let at = self.jobs.partition_point(|j| j.arrived <= job.arrived);
        self.jobs.insert(at, job);
        while self.jobs.len() > self.limits.requests || self.bytes > self.limits.bytes {
            let Some(last) = self.remove(self.jobs.len() - 1) else { break };
            self.shared.full.fetch_add(1, Ordering::Relaxed);
            refuse(last);
        }
        self.publish();
    }

    pub fn pop(&mut self) -> Option<SubmitJob> {
        let job = self.remove(0);
        self.publish();
        job
    }

    /// Counts a request that got its place after waiting.
    pub fn started(&self) {
        self.shared.started.fetch_add(1, Ordering::Relaxed);
    }

    /// Drops those whose client has left and refuses those that waited too long, or all if the server stops.
    pub fn sweep(&mut self, now: Instant) {
        let closed = self.shared.closed.load(Ordering::Acquire);
        let mut i = 0;
        while let Some(job) = self.jobs.get(i) {
            let left = job.cancelled.load(Ordering::SeqCst);
            let expired = job.arrived.is_some_and(|t| now.saturating_duration_since(t) >= self.limits.wait);
            if !(left || expired || closed) {
                i += 1;
                continue;
            }
            let Some(job) = self.remove(i) else { break };
            if left {
                self.shared.left.fetch_add(1, Ordering::Relaxed);
            } else {
                self.shared.expired.fetch_add(u64::from(!closed), Ordering::Relaxed);
                refuse(job);
            }
        }
        self.publish();
    }

    /// Answers everybody with an error of the engine.
    pub fn fail_all(&mut self, rc: i32) {
        self.bytes = 0;
        for mut job in self.jobs.drain(..) {
            let reply = SubmitReply::failed(rc, &mut job);
            let _ = job.reply_rc.send(reply);
        }
        self.publish();
    }

    fn remove(&mut self, at: usize) -> Option<SubmitJob> {
        let job = self.jobs.remove(at)?;
        self.bytes -= bytes(&job);
        Some(job)
    }

    fn publish(&self) {
        self.shared.requests.store(self.jobs.len() as u64, Ordering::Relaxed);
        self.shared.bytes.store(self.bytes as u64, Ordering::Relaxed);
    }
}

impl Drop for WaitList {
    fn drop(&mut self) {
        self.jobs.clear(); // the other ends of their channels see that no answer comes
        self.bytes = 0;
        self.publish();
    }
}

/// The same answer as without a list: all places are taken.
fn refuse(mut job: SubmitJob) {
    let reply = SubmitReply::failed(ffi::DS41_ERR_ADMISSION, &mut job);
    let _ = job.reply_rc.send(reply);
}

fn bytes(job: &SubmitJob) -> usize {
    std::mem::size_of_val(job.prompt_ids.as_slice()) + job.images.iter().map(|i| i.held_bytes()).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{sync_channel, Receiver};

    fn job(tokens: usize, arrived: Instant) -> (SubmitJob, Receiver<SubmitReply>) {
        let (reply_rc, reply) = sync_channel(1);
        let params = ffi::Ds41ReqParams {
            request_id: 1, seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0, max_tokens: 1, reasoning_effort: 0, thinking_mode: 0,
        };
        let job = SubmitJob {
            params, prompt_ids: vec![0; tokens], images: Vec::new(), opts: Default::default(), grammar: None,
            cancelled: Arc::default(), reply_rc, tok_tx: sync_channel(1).0, reserve: Arc::default(), queued_at: None,
            arrived: Some(arrived),
        };
        (job, reply)
    }

    #[test]
    fn the_last_to_come_are_refused_and_a_returning_request_keeps_its_turn() {
        let limits = Limits { requests: 3, bytes: 400, wait: Duration::from_secs(60), running: 1, tokens: 1000 };
        let mut list = WaitList::new(limits, Arc::default());
        let t = |s| Instant::now() + Duration::from_secs(s);
        let (first, second, third) = (t(1), t(2), t(3));
        let (a, _a) = job(40, second);
        let (b, b_reply) = job(40, third);
        let (big, big_reply) = job(30, t(4));
        list.push(a);
        list.push(b);
        list.push(big); // 440 bytes
        assert_eq!(big_reply.try_recv().unwrap().rc, ffi::DS41_ERR_ADMISSION);
        assert!(b_reply.try_recv().is_err());
        let (back, _back) = job(40, first); // asked for its pixels, so it is here for the second time
        list.push(back);
        assert_eq!(b_reply.try_recv().unwrap().prompt_ids.len(), 40);
        assert_eq!(list.bytes, 320);
        assert_eq!(list.pop().unwrap().arrived, Some(first));
        assert_eq!(list.pop().unwrap().arrived, Some(second));
        assert!(list.is_empty() && list.bytes == 0);
    }

    #[test]
    fn the_list_leaves_half_of_the_connections() {
        let info = |max_slots| ffi::Ds41EngineInfo { max_slots, ..unsafe { std::mem::zeroed() } };
        assert_eq!(Limits::new(&info(16), 5000, 1, 1).requests, 128);
        assert_eq!(Limits::new(&info(64), 100, 1, 1).requests, 100);
        assert_eq!((Limits::new(&info(16), 1, 1, 1).running, Limits::new(&info(128), 1, 1, 1).running), (16, 64));
    }
}
