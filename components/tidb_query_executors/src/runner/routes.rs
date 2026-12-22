// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Observe successful DAG executor opens. The physical ID in TiKV is the
//! executor's slot in the execution summary. It exists even when TiDB omits
//! every executor_id, and survives a new request for the next page.

use std::{
    borrow::Cow,
    sync::{Arc, Mutex},
};

use serde_json::{Value, json};
use tipb::ExecType;

/// Scope a capture to one SQL statement and storage fragment. Share the same
/// capture for all pages. Independent fragments use different names even if
/// they happen to have the same executor IDs.
#[derive(Clone)]
pub struct RouteCapture(Arc<Capture>);

struct Capture {
    stmt: String,
    fragment: String,
    opens: Mutex<Vec<Value>>,
    boundary: Mutex<Vec<BoundaryReceipt>>,
}

/// One boundary record per native batch and direction. Each conversion
/// interval has two clock reads. Row remapping is outside these intervals.
///
/// - `in`: a scan converting the stored cells it staged into TiForth's Arrow
///   layout (`tiforth_scan`, phase B), once per scan page with rows.
/// - `out`: the runner encoding a TiForth root's Arrow pages into the response,
///   once per batch with rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundaryReceipt {
    pub direction: &'static str,
    pub ns: u64,
    pub rows: u64,
    /// `in`: the stored bytes the conversion read. `out`: the bytes it
    /// appended to the response.
    pub bytes: u64,
}

impl RouteCapture {
    pub fn new(stmt: String, fragment: String) -> Self {
        Self(Arc::new(Capture {
            stmt,
            fragment,
            opens: Mutex::new(Vec::new()),
            boundary: Mutex::new(Vec::new()),
        }))
    }

    pub fn take(&self) -> Vec<Value> {
        std::mem::take(&mut *self.0.opens.lock().unwrap())
    }

    pub fn take_boundary(&self) -> Vec<BoundaryReceipt> {
        std::mem::take(&mut *self.0.boundary.lock().unwrap())
    }

    pub(crate) fn record_boundary(&self, receipt: BoundaryReceipt) {
        self.0.boundary.lock().unwrap().push(receipt);
    }
}

#[derive(Clone, Default)]
pub(crate) struct Routes {
    enabled: bool,
    capture: Option<RouteCapture>,
}

pub(super) enum Engine {
    Host,
    PageForward { limit: u64, paging_size: u64 },
    Tiforth,
    Native(Cow<'static, str>),
    Unknown(crate::tiforth_resolved::UnknownId),
}

impl Engine {
    pub(super) fn native(reason: &'static str) -> Self {
        Self::Native(reason.into())
    }
}

impl Routes {
    pub(crate) fn new(enabled: bool, capture: Option<RouteCapture>) -> Self {
        Self { enabled, capture }
    }

    pub(crate) fn scan(&self, slot: usize, tp: ExecType) {
        self.open(slot, tp, Engine::Host);
    }

    pub(super) fn open(&self, slot: usize, tp: ExecType, engine: Engine) {
        self.record(slot, tp, engine, None);
    }

    /// A compiled pipeline has one TiKV executor at its root. Each
    /// other operator still has its own physical summary slot.
    pub(crate) fn stream(&self, slot: usize, tp: ExecType, root: usize) {
        self.record(slot, tp, Engine::Tiforth, (slot != root).then_some(root));
    }

    fn record(&self, slot: usize, tp: ExecType, engine: Engine, owner: Option<usize>) {
        let switch = if self.enabled { "on" } else { "off" };
        let mut forward = None;
        let mut cause = None;
        let (name, reason) = match engine {
            Engine::Host => ("host", None),
            Engine::PageForward { limit, paging_size } => {
                debug_assert_eq!(tp, ExecType::TypeTopN);
                debug_assert!(limit > paging_size);
                forward = Some((limit, paging_size));
                ("host", None)
            }
            Engine::Tiforth => {
                debug_assert!(self.enabled);
                ("tiforth", None)
            }
            Engine::Unknown(id) => {
                debug_assert!(self.enabled);
                cause = Some(id);
                ("native", Some("K36".into()))
            }
            Engine::Native(reason) => (
                "native",
                Some(if self.enabled {
                    reason
                } else {
                    "switch_off".into()
                }),
            ),
        };
        if let Some(capture) = &self.capture {
            let suffix = if forward.is_some() {
                "/page-forward"
            } else {
                ""
            };
            let mut row = json!({
                "host": "tikv",
                "stmt": capture.0.stmt,
                "plan_id": format!("{}/{slot}{suffix}", capture.0.fragment),
                "operator": format!("{tp:?}"),
                "switch": switch,
                "engine": name,
            });
            if let Some(owner) = owner {
                row["folded_into"] = format!("{}/{owner}", capture.0.fragment).into();
            }
            if let Some((limit, paging_size)) = forward {
                row["limit"] = limit.into();
                row["paging_size"] = paging_size.into();
            }
            if let Some(code) = reason {
                row["reason"] = Value::String(code.into_owned());
            }
            if let Some(id) = cause {
                row["cause"] = Value::String(id.to_string());
            }
            capture.0.opens.lock().unwrap().push(row);
        } else {
            // A normal storage request has no replay case ID. Keep its
            // observation in the request log without inventing an SQL ID.
            if let Some(owner) = owner {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => slot, "operator" => ?tp, "switch" => switch,
                    "engine" => name, "folded_into" => owner);
            } else if let Some((limit, paging_size)) = forward {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => %format_args!("{slot}/page-forward"), "operator" => ?tp,
                    "switch" => switch, "engine" => name, "limit" => limit, "paging_size" => paging_size);
            } else if let Some(id) = cause {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => slot, "operator" => ?tp, "switch" => switch,
                    "engine" => name, "reason" => "K36", "cause" => %id);
            } else if let Some(code) = reason {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => slot, "operator" => ?tp, "switch" => switch,
                    "engine" => name, "reason" => %code);
            } else {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => slot, "operator" => ?tp, "switch" => switch, "engine" => name);
            }
        }
    }
}
