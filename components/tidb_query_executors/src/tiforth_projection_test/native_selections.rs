// Testexport observers for unmodified physical plans, including repeated or
// absent executor IDs.
use std::{
    collections::HashMap,
    sync::{
        LazyLock, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use tipb::{ExecType, Executor};

use super::{Observation, observe as observe_id};
pub use crate::util::scan_executor::field_type_from_column_info;

struct Registered {
    executors: Vec<Executor>,
    ids: HashMap<usize, String>,
    token: u64,
}

static PLANS: LazyLock<Mutex<Vec<Registered>>> = LazyLock::new(Mutex::default);
static NEXT: AtomicU64 = AtomicU64::new(0);

pub struct Selections {
    pub stages: Vec<(usize, Observation)>,
    token: u64,
}

pub fn observe(executors: &[Executor]) -> Selections {
    observe_stages(executors, false)
}

pub fn observe_with_projection(executors: &[Executor]) -> Selections {
    observe_stages(executors, true)
}

fn observe_stages(executors: &[Executor], projection: bool) -> Selections {
    let token = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut ids = HashMap::new();
    let mut stages = Vec::new();
    for (ordinal, node) in executors.iter().enumerate() {
        if node.get_tp() == ExecType::TypeSelection
            || (projection && node.get_tp() == ExecType::TypeProjection)
        {
            let id = format!("\0TiForth native stage {token}/{ordinal}");
            stages.push((ordinal, observe_id(&id)));
            ids.insert(ordinal, id);
        }
    }
    let mut plans = PLANS.lock().unwrap();
    assert!(
        !plans.iter().any(|plan| plan.executors == executors),
        "an identical physical plan already has an active stage observer"
    );
    plans.push(Registered {
        executors: executors.to_vec(),
        ids,
        token,
    });
    Selections { stages, token }
}

pub(crate) fn lookup(executors: &[Executor]) -> Option<HashMap<usize, String>> {
    PLANS
        .lock()
        .unwrap()
        .iter()
        .find(|plan| plan.executors == executors)
        .map(|plan| plan.ids.clone())
}

impl Drop for Selections {
    fn drop(&mut self) {
        PLANS
            .lock()
            .unwrap()
            .retain(|plan| plan.token != self.token);
    }
}
