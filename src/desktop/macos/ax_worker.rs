//! Keep blocking AX calls off both the capture pool and the async executor.
use super::{CheckResult, DesktopError, protected::ProtectedEntryReason};
use crate::subprocess::{HelperKind, STATELESS_TIMEOUT};
use std::{cell::Cell, time::Duration};
use tokio::{
    sync::{Mutex, MutexGuard, oneshot},
    time::{Instant, sleep, timeout_at},
};

thread_local! {
    static DEADLINE: Cell<Option<std::time::Instant>> = const { Cell::new(None) };
}

/// One query sends dozens of AX messages, each with its own 150 ms timeout.
/// Check this before every message, or a slow application keeps the worker
/// for seconds after its caller has given up.
pub(crate) fn in_time() -> bool {
    DEADLINE
        .get()
        .is_none_or(|deadline| std::time::Instant::now() < deadline)
}

// This is the escalation boundary for a supervised SemanticSnapshot / SemanticEntry
// helper if the Aqua permanent-hang test fails. No CF objects cross this boundary.
pub(crate) async fn native<T: Send + 'static>(
    slot: &'static Mutex<()>,
    kind: HelperKind,
    query: impl FnOnce() -> Result<T, DesktopError> + Send + 'static,
) -> Result<T, DesktopError> {
    let guard = slot
        .try_lock()
        .map_err(|_| DesktopError::Unavailable("AX worker busy".into()))?;
    run(guard, kind, query).await
}

/// Wait for the slot instead of failing. The caller must bound this future.
/// Dropping it while it is queued starts no thread.
pub(crate) async fn queued<T: Send + 'static>(
    slot: &'static Mutex<()>,
    kind: HelperKind,
    query: impl FnOnce() -> Result<T, DesktopError> + Send + 'static,
) -> Result<T, DesktopError> {
    run(slot.lock().await, kind, query).await
}

async fn run<T: Send + 'static>(
    guard: MutexGuard<'static, ()>,
    kind: HelperKind,
    query: impl FnOnce() -> Result<T, DesktopError> + Send + 'static,
) -> Result<T, DesktopError> {
    let (reply, result) = oneshot::channel();
    std::thread::Builder::new()
        .name(format!("AX {kind:?}"))
        .spawn(move || {
            DEADLINE.set(Some(std::time::Instant::now() + STATELESS_TIMEOUT));
            let sample = query();
            drop(guard);
            let _ = reply.send(sample);
        })
        .map_err(|e| DesktopError::Backend(e.to_string()))?;
    result
        .await
        .map_err(|_| DesktopError::Backend("AX worker stopped".into()))?
}

// A stale NSWorkspace sample may be overruled only by a timely positive
// match. A hung application retains this slot, never the capture pool.
async fn focus_sample<T: Send + 'static>(
    query: impl FnOnce() -> Option<T> + Send + 'static,
) -> Option<T> {
    static FOCUS: Mutex<()> = Mutex::const_new(());
    let deadline = Instant::now() + Duration::from_millis(150);
    let task = queued(&FOCUS, HelperKind::SemanticSnapshot, move || Ok(query()));
    let sample = timeout_at(deadline, task).await.ok()?.ok()??;
    (Instant::now() < deadline).then_some(sample)
}

#[cfg(test)]
pub(crate) async fn confirm_frontmost<T: Eq + Send + 'static>(
    expected: T,
    query: impl FnOnce() -> Option<T> + Send + 'static,
) -> bool {
    focus_sample(query).await == Some(expected)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Hit {
    pub pid: i32,
    pub window: u32,
    pub point: (i32, i32),
}

/// Both probes share the original deadline and the same bounded worker.
/// Quartz must sample again after AX, even if the first scan matched.
pub(super) async fn confirm_hit(
    expected: Hit,
    ax: impl FnOnce() -> Option<Hit> + Send + 'static,
    quartz: impl FnOnce() -> CheckResult + Send + 'static,
) -> CheckResult {
    if expected.pid <= 0 || expected.pid as u32 == std::process::id() || expected.window == 0 {
        return CheckResult::Unavailable;
    }
    confirm_focus(expected, ax, quartz).await
}

/// The same proof for a target without a press point: AX must name the pinned
/// window as focused before Quartz samples again.
pub(super) async fn confirm_focus<T: Eq + Send + 'static>(
    expected: T,
    ax: impl FnOnce() -> Option<T> + Send + 'static,
    quartz: impl FnOnce() -> CheckResult + Send + 'static,
) -> CheckResult {
    focus_sample(move || {
        if ax()? != expected {
            return Some(CheckResult::Changed);
        }
        Some(quartz())
    })
    .await
    .unwrap_or(CheckResult::Unavailable)
}

// Only root acquisition can return a retryable failure. Busy slots, worker
// errors, exclusions and a completed (even partial) traversal are terminal.
pub(crate) async fn retry_snapshot<T, F>(
    budget: Duration,
    mut attempt: impl FnMut(Instant) -> F,
) -> Result<T, DesktopError>
where
    F: Future<Output = Result<Result<T, ProtectedEntryReason>, DesktopError>>,
{
    const EARLY: Duration = Duration::from_millis(80);
    const DELAY: Duration = Duration::from_millis(20);
    let start = Instant::now();
    let deadline = start + budget.min(STATELESS_TIMEOUT);
    let timed_out = || DesktopError::Unavailable("AX snapshot timed out".into());
    let sample = timeout_at(deadline, async {
        if Instant::now() >= deadline {
            return Err(timed_out());
        }
        let first = attempt(deadline).await?;
        if matches!(first, Err(ProtectedEntryReason::CannotComplete))
            && start.elapsed() <= EARLY
            && Instant::now() + DELAY < deadline
        {
            // Dropping the caller during this delay cannot launch another AX thread.
            sleep(DELAY).await;
            if Instant::now() >= deadline {
                return Err(timed_out());
            }
            attempt(deadline).await
        } else {
            Ok(first)
        }
    })
    .await
    .map_err(|_| timed_out())??;
    // Tokio may poll a simultaneously-ready result before its timer.
    if Instant::now() >= deadline {
        return Err(timed_out());
    }
    sample.map_err(|_| DesktopError::Unavailable("AX focused window unavailable".into()))
}

#[tokio::test]
async fn foreground_confirmation_is_bounded_and_does_not_replace_a_stalled_worker() {
    use CheckResult::{Changed, Matched, Unavailable};
    let pin = Hit {
        pid: std::process::id() as i32 + 1,
        window: 8,
        point: (-20, 30),
    };
    let own = Hit {
        pid: std::process::id() as i32,
        ..pin
    };
    assert_eq!(
        confirm_hit(own, || panic!("own hit"), || Matched).await,
        Unavailable
    );
    for result in [Matched, Changed, Unavailable] {
        assert_eq!(
            confirm_hit(pin, move || Some(pin), move || result).await,
            result
        );
    }
    for conflict in [
        None,
        Some(Hit {
            pid: pin.pid + 1,
            ..pin
        }),
        Some(Hit { window: 9, ..pin }),
        Some(Hit {
            point: (-19, 30),
            ..pin
        }),
    ] {
        assert_eq!(
            confirm_hit(pin, move || conflict, || panic!("AX failed")).await,
            if conflict.is_some() {
                Changed
            } else {
                Unavailable
            }
        );
    }
    assert_eq!(confirm_focus(7, || Some(7), || Matched).await, Matched);
    assert_eq!(confirm_focus(7, || Some(7), || Changed).await, Changed);
    assert_eq!(
        confirm_focus(7, || Some(8), || panic!("wrong window")).await,
        Changed
    );
    assert_eq!(
        confirm_focus(7, || None, || panic!("no focus")).await,
        Unavailable
    );
    assert!(confirm_frontmost(42, || Some(42)).await);
    assert!(!confirm_frontmost(42, || Some(41)).await);
    assert!(!confirm_frontmost(42, || None).await);
    let (release, blocked) = std::sync::mpsc::channel();
    let (finished, done) = oneshot::channel();
    assert_eq!(
        confirm_hit(
            pin,
            move || Some(pin),
            move || {
                let _ = blocked.recv_timeout(Duration::from_secs(2));
                let _ = finished.send(());
                Matched
            }
        )
        .await,
        Unavailable
    );
    assert!(!confirm_frontmost(42, || Some(42)).await);
    release.send(()).unwrap();
    done.await.unwrap();
}
